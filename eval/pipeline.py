"""Runs the app's own retrieval agent against one config, on a local Qdrant."""
import json
import pickle
import time
import warnings

from qdrant_client import QdrantClient

from app.agents.retrieval_agent import RetrievalAgent
from app.ingestion import chunker
from app.query_transform.query_rewriter import QueryRewriter
from app.reranking import reranker as reranker_module
from app.vectordb import vector_store
from app.vectordb.vector_store import VectorStoreManager
from eval import configs
from eval.corpus import load_corpus, sha256
from eval.llm import CachedLLM

RRF_K = 60


def collection_name(config) -> str:
    return f"eval_cs{config['size']}_ov{config['overlap']}_hdr{int(config['header'])}"


def chunk_page(url: str, text: str, size: int, overlap: int, header: bool):
    """The app's chunker, plus each chunk's offsets in the page text."""
    from langchain_core.documents import Document

    chunker.CHUNK_SIZE, chunker.CHUNK_OVERLAP = size, overlap
    chunker.CONTEXT_HEADER_ENABLED = header
    chunks = chunker.DocumentChunker.split_documents(
        [Document(page_content=text, metadata={"source": url})])
    previous, previous_end = -1, 0
    for index, chunk in enumerate(chunks):
        body = chunk.page_content.split("\n\n", 1)[1] if header else chunk.page_content
        # A chunk starts at most `overlap` characters before the previous one ends.
        start = text.find(body, max(previous + 1, previous_end - overlap))
        if start < 0:
            raise ValueError(f"Chunk {index} of {url} is not in the page text")
        chunk.metadata.update(start=start, end=start + len(body), chunk_index=index)
        previous, previous_end = start, start + len(body)
    return chunks


class Index:
    """One ingested collection. Built once per (size, overlap, header)."""

    def __init__(self, config):
        self.name = collection_name(config)
        chunks = []
        for page in load_corpus().values():
            chunks += chunk_page(page["url"], page["text"], config["size"], config["overlap"], config["header"])
        self.chunks = {(c.metadata["source"], c.metadata["chunk_index"]): c for c in chunks}
        self.mean_length = sum(len(c.page_content) for c in chunks) / len(chunks)
        self.use()
        if not VectorStoreManager.client().collection_exists(self.name) or VectorStoreManager.count() != len(chunks):
            VectorStoreManager.clear_database()
            VectorStoreManager.upsert_chunks(chunks)

    def use(self):
        if not self.name.startswith("eval_"):
            raise ValueError("The eval only writes to eval_ collections")
        vector_store.QDRANT_COLLECTION = self.name


def use_local_qdrant():
    warnings.filterwarnings("ignore", message="Payload indexes have no effect")
    configs.QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    VectorStoreManager._client = QdrantClient(path=str(configs.QDRANT_PATH))


class _RewriteLLM:
    """Looks like the chat model to QueryRewriter, but goes through the cache.
    QueryRewriter swallows errors, so failures are remembered here."""

    def __init__(self):
        self.llm = CachedLLM(configs.GENERATOR_MODEL, reasoning_effort=None)
        self.error = None

    def with_structured_output(self, schema):
        def invoke(prompt):
            try:
                return self.llm.structured(prompt, schema, method="function_calling")
            except Exception as e:
                self.error = e
                raise

        return type("Structured", (), {"invoke": staticmethod(invoke)})


def frozen_rewrites(questions) -> dict:
    """{question: sub-queries}, made once and reused by every config."""
    path = configs.REWRITES_PATH
    rewrites = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    llm = _RewriteLLM()
    rewriter = QueryRewriter(llm)
    for question in questions:
        if question in rewrites:
            continue
        queries = rewriter.rewrite(question, "")
        if llm.error:
            raise RuntimeError(f"Rewrite failed, nothing saved for it: {llm.error}")
        rewrites[question] = queries
        path.write_text(json.dumps(rewrites, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  rewrote {len(rewrites)}: {question[:60]}", flush=True)
    return rewrites


class _Retriever:
    def __init__(self, mode):
        self.mode = mode
        self.rankings = []

    def retrieve(self, query):
        docs = VectorStoreManager.search(query, mode=self.mode)
        self.rankings.append([(d.metadata["source"], d.metadata["chunk_index"]) for d in docs])
        return docs


class _NoReranker:
    """Reranker off: rank-fuses the per-query result lists."""

    def __init__(self, retriever):
        self.retriever = retriever

    def rerank(self, queries, documents):
        score = {}
        for ranking in self.retriever.rankings:
            for rank, key in enumerate(ranking):
                score[key] = score.get(key, 0.0) + 1 / (RRF_K + rank + 1)

        def key_of(d):
            return d.metadata["source"], d.metadata["chunk_index"]

        ordered = sorted(documents, key=lambda d: -score[key_of(d)])
        return [(d, score[key_of(d)]) for d in ordered]


class CachedScores:
    """Wraps the cross-encoder. Configs share many (query, chunk) pairs, so each
    is scored once and kept on disk with the time it took; `spent_ms` then
    reports what a query would have cost without the cache."""

    def __init__(self, model, path=configs.CACHE_DIR / "rerank_scores.pkl"):
        self.model, self.path = model, path
        self.scores = pickle.loads(path.read_bytes()) if path.exists() else {}
        self.spent_ms = 0.0

    def predict(self, pairs):
        keys = [sha256(f"{query}\x00{text}") for query, text in pairs]
        missing = {k: p for k, p in zip(keys, pairs) if k not in self.scores}
        if missing:
            start = time.perf_counter()
            fresh = self.model.predict(list(missing.values()))
            each = (time.perf_counter() - start) * 1000 / len(missing)
            self.scores.update({k: (float(s), each) for k, s in zip(missing, fresh)})
        self.spent_ms += sum(self.scores[k][1] for k in keys)
        return [self.scores[k][0] for k in keys]

    def save(self):
        self.path.write_bytes(pickle.dumps(self.scores))


class _Rewriter:
    def __init__(self, rewrites):
        self.rewrites = rewrites

    def rewrite(self, query, history):
        return self.rewrites[query] if self.rewrites else [query]


def retrieve(index, config, question, rewrites, reranker, pool):
    """The app's retrieval agent with this config. Returns its result dict, with
    "docs" holding up to `pool` ranked (doc, score) pairs."""
    index.use()
    vector_store.VECTOR_TOP_K = vector_store.BM25_TOP_K = vector_store.FUSION_TOP_K = pool
    reranker_module.FINAL_TOP_K = pool
    retriever = _Retriever(config["mode"])
    agent = RetrievalAgent(
        retriever,
        reranker if config["reranker"] else _NoReranker(retriever),
        _Rewriter(rewrites if config["rewriter"] else None),
    )
    return agent.run_agentic_retrieval(question, "")


def span(chunk):
    return (chunk.metadata["source"], chunk.metadata["start"], chunk.metadata["end"])


def neighbour_groups(index, docs, budget):
    """Each hit plus chunk_index +/- 1, in rank order, until the merged text
    would exceed `budget` characters."""
    from eval.metrics import merge

    header = index.mean_length - sum(e - s for _, s, e in map(span, index.chunks.values())) / len(index.chunks)
    groups, chosen = [], []
    for doc in docs:
        source, i = doc.metadata["source"], doc.metadata["chunk_index"]
        group = [span(index.chunks[(source, j)]) for j in (i - 1, i, i + 1) if (source, j) in index.chunks]
        merged = merge(chosen + group)
        if groups and sum(e - s + header for _, s, e in merged) > budget:
            break
        groups.append(group)
        chosen += group
    return groups
