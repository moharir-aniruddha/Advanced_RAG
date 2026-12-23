"""Runs the golden questions through the app's real retrieval + generation, then scores them.

The app's own RetrievalAgent and ResponseGenerator are reused; only the LLM is injected (the
cached, rate-limited, ledgered one from eval.llm). app.main is never imported here. A fresh
session id per question keeps conversation history out of every prompt.

Retrieval metrics are computed on the chunks that actually went to the generator: if the
retrieval gate refused (status != "ok") nothing was sent, so there are no chunks and that
shows up as recall 0 and a refusal.
"""
import json
import uuid
from dataclasses import dataclass
from pathlib import Path

from eval import metrics
from eval.dataset import ANSWERABLE
from eval.judge import AnswerVerdict, ContextVerdict
from eval.llm import QuotaStop


class ChunkOffsetError(RuntimeError):
    """A retrieved chunk could not be placed at exactly one position in its page's text."""


def locate_chunk(pages, doc):
    """Chunk with body offsets found by searching the frozen page text for the chunk body.

    The chunker does not record where a chunk starts, and it is not changed. A body that is not
    on its page, or that occurs more than once there, is an error (never a guess).
    """
    page = doc.metadata.get("page")
    page_text = pages.get(page)
    if page_text is None:
        raise ChunkOffsetError(f"retrieved chunk is from page {page!r}, which is not in the frozen text")
    body = metrics.strip_header(doc.page_content)
    positions, at = [], page_text.find(body)
    while at != -1 and len(positions) < 2:
        positions.append(at)
        at = page_text.find(body, at + 1)
    if not positions:
        raise ChunkOffsetError(f"chunk {doc.metadata.get('chunk_index')} body is not in page {page}: {body[:60]!r}")
    if len(positions) > 1:
        raise ChunkOffsetError(
            f"chunk {doc.metadata.get('chunk_index')} body occurs more than once on page {page}: {body[:60]!r}"
        )
    return metrics.Chunk(page=page, start=positions[0], end=positions[0] + len(body), text=body)


class RecordingAgent:
    """Wraps the app's RetrievalAgent and remembers its last result (the chunks sent to the LLM)."""

    def __init__(self, agent):
        self.agent = agent
        self.last = None

    def run_agentic_retrieval(self, query, chat_history):
        self.last = self.agent.run_agentic_retrieval(query, chat_history)
        return self.last


def build_pipeline(llm):
    """The app's ResponseGenerator with an injected llm, plus its recording retrieval agent."""
    from app.generation.generator import ResponseGenerator
    from app.memory.conversation_memory import ConversationMemory

    generator = ResponseGenerator(llm, ConversationMemory())
    generator.retrieval_agent = RecordingAgent(generator.retrieval_agent)
    return generator


NO_CONTEXT_REASON = "the retrieval gate refused, so no context was sent to the generator"


@dataclass
class QuestionRecord:
    entry: dict
    answer: str
    status: str
    queries: list
    chunks: list          # retrieved chunks actually sent (metrics.Chunk)
    retrieved: list       # [{page, start, end, chunk_index, score}]
    citations: list
    timings: dict
    metrics: dict
    context_outcome: object
    answer_outcome: object
    llm_errors: list
    judge_errors: list

    def to_json(self):
        def outcome(o):
            if o is None:
                return None
            return {"ok": o.ok, "error": o.error, "raw": o.raw, "model": o.model, "cached": o.cached,
                    "synthetic": o.extra.get("synthetic", False)}
        return {
            "id": self.entry["id"], "category": self.entry["category"], "question": self.entry["question"],
            "answer": self.answer, "status": self.status, "queries": self.queries,
            "retrieved": self.retrieved, "citations": self.citations, "timings": self.timings,
            "metrics": self.metrics, "context_judge": outcome(self.context_outcome),
            "answer_judge": outcome(self.answer_outcome),
            "llm_errors": self.llm_errors, "judge_errors": self.judge_errors,
        }


def _llm_timings(app_gateway, calls_before, timings, retrieval_timings):
    """Latency with the LLM stages taken from the recorded call time, so cached re-runs report the
    original latency instead of ~0. The local stages (retrieve, rerank) are measured this run."""
    new_calls = app_gateway.calls[calls_before:]
    rewrite = next((c["elapsed_ms"] for c in new_calls if c["schema"] != "text"), 0.0)
    generate = next((c["elapsed_ms"] for c in new_calls if c["schema"] == "text"), 0.0)
    out = {
        "rewrite_ms": rewrite,
        "retrieve_ms": retrieval_timings.get("retrieve_ms", 0.0),
        "rerank_ms": retrieval_timings.get("rerank_ms", 0.0),
        "generate_ms": generate,
    }
    out["total_ms"] = round(sum(out.values()), 2)
    return out


def run_question(entry, generator, pages, app_gateway, judge=None):
    """Runs one question end to end and scores it. QuotaStop propagates (the caller stops the run)."""
    calls_before = len(app_gateway.calls)
    errors_before = len(app_gateway.errors)
    result = generator.generate_response(entry["question"], session_id=f"eval-{uuid.uuid4().hex[:12]}")
    retrieval = generator.retrieval_agent.last
    status = retrieval["status"]
    sent = retrieval["docs"] if status == "ok" else []
    chunks = [locate_chunk(pages, doc) for doc, _score in sent]
    scores = {id(doc): score for doc, score in sent}
    retrieved = [
        {"page": c.page, "start": c.start, "end": c.end, "chunk_index": doc.metadata.get("chunk_index"),
         "score": round(float(scores[id(doc)]), 4)}
        for c, (doc, _s) in zip(chunks, sent)
    ]
    timings = _llm_timings(app_gateway, calls_before, result["timings"], retrieval["timings"])
    run = {"answer": result["answer"], "citations": result["citations"], "timings": timings,
           "rewrote": retrieval.get("rewrote")}

    context_outcome = answer_outcome = None
    judge_errors = []
    if entry["category"] in ANSWERABLE and judge is not None:
        context_outcome, answer_outcome = _judge_answerable(entry, run["answer"], chunks, status, judge)
        judge_errors = [o.error for o in (context_outcome, answer_outcome) if not o.ok]
    m = metrics.question_metrics(
        entry, chunks, run,
        context_outcome.verdict if context_outcome and context_outcome.ok else None,
        answer_outcome.verdict if answer_outcome and answer_outcome.ok else None,
    )
    return QuestionRecord(
        entry=entry, answer=result["answer"], status=status, queries=retrieval["queries"], chunks=chunks,
        retrieved=retrieved, citations=result["citations"], timings=timings, metrics=m,
        context_outcome=context_outcome, answer_outcome=answer_outcome,
        llm_errors=[e["error"] for e in app_gateway.errors[errors_before:]], judge_errors=judge_errors,
    )


def _judge_answerable(entry, answer, chunks, status, judge):
    from eval.judge import JudgeOutcome

    if status != "ok":
        # Nothing was sent to the generator and it refused: score it without spending judge calls.
        context = JudgeOutcome(ok=True, model="none", extra={"synthetic": True}, verdict=ContextVerdict(
            labels=[], contains_expected_information=False, reasons=[], reason=NO_CONTEXT_REASON))
        grade = JudgeOutcome(ok=True, model="none", extra={"synthetic": True}, verdict=AnswerVerdict(
            claims=[], correctness=0.0, correctness_reason=NO_CONTEXT_REASON,
            relevancy=0.0, relevancy_reason=NO_CONTEXT_REASON))
        return context, grade
    return judge.judge_context(entry, chunks), judge.judge_answer(entry, answer, chunks)


def run_questions(entries, generator, pages, app_gateway, judge, raw_dir=None, on_record=None):
    """Runs entries in order. Stops at the first QuotaStop; returns (records, stop_reason or None)."""
    records = []
    for entry in entries:
        try:
            record = run_question(entry, generator, pages, app_gateway, judge)
        except QuotaStop as stop:
            return records, stop.reason
        records.append(record)
        if raw_dir is not None:
            raw_dir = Path(raw_dir)
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / f"{entry['id']}.json").write_text(
                json.dumps(record.to_json(), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        if on_record:
            on_record(record)
    return records, None
