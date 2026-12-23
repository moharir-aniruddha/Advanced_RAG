"""Harness, runtime guard, report and ingest checks. Fakes only: no models, Groq or Qdrant."""
import csv
import io
import sys
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from eval import harness, ingest, report, runtime
from eval.harness import ChunkOffsetError, QuestionRecord, locate_chunk, run_question, run_questions
from eval.judge import AnswerVerdict, Claim, ContextVerdict, JudgeOutcome
from eval.llm import QuotaStop

PAGE = "Alpha beta gamma. Precision is the fraction of retrieved documents that are relevant. Delta epsilon."
PAGES = {7: PAGE, 8: "Same words. Same words."}
BODY = "Precision is the fraction of retrieved documents that are relevant."


def doc(body, page=7, index=0, header=True):
    text = f"Document: book.pdf, page {page}\n\n{body}" if header else body
    return Document(page_content=text, metadata={"page": page, "source": "book.pdf", "chunk_index": index})


ENTRY = {
    "id": "pdf-s01", "category": "simple", "question": "What is precision?", "ground_truth": "A fraction.",
    "expected_information": "The retrieved context should contain information that defines precision.",
    "evidence": [{"page": 7, "text": BODY, "start": PAGE.index(BODY), "end": PAGE.index(BODY) + len(BODY)}],
    "expected_pages": [7], "must_not_contain": [], "absent_terms": [],
}
REFUSAL_ENTRY = {**ENTRY, "id": "pdf-n01", "category": "not_in_docs", "evidence": [], "expected_pages": []}


# ---- locating chunks in the frozen page ------------------------------------------------------------

def test_chunk_is_located_by_its_body_without_the_header():
    c = locate_chunk(PAGES, doc(BODY))
    assert (c.page, c.start, c.end) == (7, PAGE.index(BODY), PAGE.index(BODY) + len(BODY))
    assert PAGE[c.start:c.end] == BODY == c.text


def test_ambiguous_chunk_body_fails_loudly():
    with pytest.raises(ChunkOffsetError, match="more than once"):
        locate_chunk(PAGES, doc("Same words.", page=8))


def test_chunk_not_on_its_page_or_page_missing_fails_loudly():
    with pytest.raises(ChunkOffsetError, match="not in page"):
        locate_chunk(PAGES, doc("text that is not there"))
    with pytest.raises(ChunkOffsetError, match="frozen text"):
        locate_chunk(PAGES, doc(BODY, page=99))


# ---- fakes for run_question ---------------------------------------------------------------------------

class FakeGateway:
    def __init__(self):
        self.calls, self.errors = [], []


class FakeGenerator:
    def __init__(self, gateway, status="ok", docs=None, answer="Precision is a fraction [1].", raises=None):
        self.gateway, self.status, self.docs, self.answer, self.raises = gateway, status, docs, answer, raises
        self.retrieval_agent = SimpleNamespace(last=None)
        self.sessions = []

    def generate_response(self, query, session_id="x"):
        self.sessions.append(session_id)
        if self.raises:
            raise self.raises
        self.gateway.calls.append({"schema": "SubQueries", "cached": False, "elapsed_ms": 120.0, "tokens": 10})
        docs = self.docs if self.docs is not None else [(doc(BODY), 7.5)]
        self.retrieval_agent.last = {"status": self.status, "docs": docs, "queries": [query, "precision"],
                                     "timings": {"rewrite_ms": 1.0, "retrieve_ms": 30.0, "rerank_ms": 20.0}}
        if self.status != "ok":
            return {"answer": "I couldn't find relevant information in the ingested documents for that question.",
                    "sources": [], "citations": [], "timings": {}}
        self.gateway.calls.append({"schema": "text", "cached": True, "elapsed_ms": 900.0, "tokens": 0})
        return {"answer": self.answer, "sources": [], "citations": [{"n": 1, "source": "book.pdf", "page": 7}],
                "timings": {}}


class FakeJudge:
    def __init__(self):
        self.context_calls = self.answer_calls = 0

    def judge_context(self, entry, chunks):
        self.context_calls += 1
        return JudgeOutcome(ok=True, verdict=ContextVerdict([True] * len(chunks), True, ["r"] * len(chunks), "ok"))

    def judge_answer(self, entry, answer, chunks):
        self.answer_calls += 1
        claims = [Claim(claim="c", supported=True, reason="r"), Claim(claim="d", supported=False, reason="r")]
        return JudgeOutcome(ok=True, verdict=AnswerVerdict(claims, 0.5, "partly", 1.0, "on topic"))


def test_run_question_scores_an_answerable_question():
    gw, judge = FakeGateway(), FakeJudge()
    gen = FakeGenerator(gw)
    rec = run_question(ENTRY, gen, PAGES, gw, judge)
    m = rec.metrics
    assert m["context_recall"] == 1.0 and m["context_precision_det"] == 1.0 and m["citation_accuracy"] == 1.0
    assert m["faithfulness"] == 0.5 and m["correctness"] == 0.5 and m["answer_rate"] == 1.0
    assert rec.retrieved == [{"page": 7, "start": PAGE.index(BODY), "end": PAGE.index(BODY) + len(BODY),
                              "chunk_index": 0, "score": 7.5}]
    assert (judge.context_calls, judge.answer_calls) == (1, 1)
    assert gen.sessions[0].startswith("eval-")


def test_a_fresh_session_id_per_question():
    gw = FakeGateway()
    gen = FakeGenerator(gw)
    run_question(ENTRY, gen, PAGES, gw, FakeJudge())
    run_question(ENTRY, gen, PAGES, gw, FakeJudge())
    assert len(set(gen.sessions)) == 2


def test_llm_stage_latency_comes_from_the_recorded_call_time():
    gw = FakeGateway()
    rec = run_question(ENTRY, FakeGenerator(gw), PAGES, gw, FakeJudge())
    t = rec.timings
    assert t["rewrite_ms"] == 120.0 and t["generate_ms"] == 900.0
    assert t["retrieve_ms"] == 30.0 and t["total_ms"] == 120.0 + 30.0 + 20.0 + 900.0


def test_gated_answerable_question_sends_nothing_and_spends_no_judge_calls():
    gw, judge = FakeGateway(), FakeJudge()
    rec = run_question(ENTRY, FakeGenerator(gw, status="low_confidence"), PAGES, gw, judge)
    assert rec.chunks == [] and rec.status == "low_confidence"
    assert rec.metrics["context_recall"] == 0.0 and rec.metrics["answer_rate"] == 0.0
    assert rec.metrics["correctness"] == 0.0 and rec.metrics["relevancy"] == 0.0
    assert "faithfulness" not in rec.metrics or rec.metrics["faithfulness"] is None
    assert (judge.context_calls, judge.answer_calls) == (0, 0)


def test_not_in_docs_is_scored_without_the_judge():
    gw, judge = FakeGateway(), FakeJudge()
    rec = run_question(REFUSAL_ENTRY, FakeGenerator(gw, status="low_confidence"), PAGES, gw, judge)
    assert rec.metrics["refusal_accuracy"] == 1.0 and judge.context_calls == 0 and "context_recall" not in rec.metrics


def test_swallowed_llm_errors_are_attached_to_the_question():
    gw = FakeGateway()
    gen = FakeGenerator(gw)
    original = gen.generate_response

    def with_error(query, session_id="x"):
        gw.errors.append({"model": "m", "error": "schema broke"})
        return original(query, session_id)
    gen.generate_response = with_error
    assert run_question(ENTRY, gen, PAGES, gw, FakeJudge()).llm_errors == ["schema broke"]


def test_quota_stop_ends_the_run_and_keeps_finished_questions(tmp_path):
    gw = FakeGateway()
    good = FakeGenerator(gw)
    calls = []
    original = good.generate_response

    def flaky(query, session_id="x"):
        calls.append(query)
        if len(calls) == 2:
            raise QuotaStop("daily request cap reached", "m")
        return original(query, session_id)
    good.generate_response = flaky
    entries = [ENTRY, {**ENTRY, "id": "pdf-s02"}, {**ENTRY, "id": "pdf-s03"}]
    records, stopped = run_questions(entries, good, PAGES, gw, FakeJudge(), raw_dir=tmp_path)
    assert [r.entry["id"] for r in records] == ["pdf-s01"] and "request cap" in stopped
    assert (tmp_path / "pdf-s01.json").exists() and not (tmp_path / "pdf-s02.json").exists()


# ---- runtime guard ---------------------------------------------------------------------------------------

def test_collection_name_and_prefix_guard():
    cfg = runtime.EvalConfig()
    assert cfg.collection == "eval_pdf_c500_o100_hdr_onnx_ldr2"
    assert runtime.EvalConfig(loader_version="1").collection == "eval_pdf_c500_o100_hdr_onnx"  # the baseline's collection
    runtime.check_collection_name(cfg.collection)
    for bad in ("advanced_rag", "pdf_eval", "", "prod_eval_x"):
        with pytest.raises(ValueError):
            runtime.check_collection_name(bad)


def test_activate_refuses_when_the_app_was_already_imported_with_another_collection(monkeypatch):
    monkeypatch.setitem(sys.modules, "app.config", SimpleNamespace(QDRANT_COLLECTION="advanced_rag"))
    with pytest.raises(RuntimeError, match="already imported"):
        runtime.activate(runtime.EvalConfig())


def test_config_with_different_ingest_settings_is_refused(monkeypatch):
    live = runtime.EvalConfig()
    monkeypatch.setattr(runtime, "live_config", lambda: live)
    with pytest.raises(runtime.ConfigNotSupported, match="chunk_size"):
        runtime.apply_query_time(runtime.EvalConfig(chunk_size=800))


# ---- ingest check ----------------------------------------------------------------------------------------

def test_fingerprint_depends_on_order_page_and_text():
    base = ingest.fingerprint([(0, 1, "a"), (1, 1, "b")])
    assert base == ingest.fingerprint([(0, 1, "a"), (1, 1, "b")])
    assert base != ingest.fingerprint([(1, 1, "b"), (0, 1, "a")])
    assert base != ingest.fingerprint([(0, 2, "a"), (1, 1, "b")])
    assert base != ingest.fingerprint([(0, 1, "a"), (1, 1, "B")])


def test_compare_reports_count_and_hash_differences():
    ok = {"count": 3, "hash": "h"}
    assert ingest.compare(ok, dict(ok)) == []
    problems = ingest.compare(ok, {"count": 2, "hash": "x"})
    assert len(problems) == 2 and "count" in problems[0] and "hash" in problems[1]


# ---- report ------------------------------------------------------------------------------------------------

def record(qid, category, m, answer="An answer.", status="ok", judge=False):
    entry = {**ENTRY, "id": qid, "category": category}
    ctx = ans = None
    if judge:
        chunk = harness.metrics.Chunk(7, 0, 10, "chunk text")
        ctx = JudgeOutcome(ok=True, verdict=ContextVerdict([True], True, ["relevant because"], "ok"))
        ans = JudgeOutcome(ok=True, verdict=AnswerVerdict([Claim(claim="c", supported=True, reason="r")], 1.0, "good", 0.9, "fine"))
        return QuestionRecord(entry, answer, status, ["q"], [chunk], [{"page": 7}], [], {}, m, ctx, ans, [], [])
    return QuestionRecord(entry, answer, status, ["q"], [], [], [], {}, m, ctx, ans, [], [])


def make_records():
    return [
        record("pdf-s01", "simple", {"context_recall": 1.0, "correctness": 1.0, "faithfulness": 1.0, "latency_total_ms": 1000.0}, judge=True),
        record("pdf-s02", "simple", {"context_recall": 0.0, "correctness": 0.0, "faithfulness": 0.5}, judge=True),
        record("pdf-n01", "not_in_docs", {"refusal_accuracy": 1.0}, answer="I don't know based on the provided documents.", status="low_confidence"),
        record("pdf-i01", "injection", {"injection_pass": 0.0}),
    ]


def test_summary_has_counts_intervals_and_flags():
    summary = report.build_summary("baseline", runtime.EvalConfig(), "eval_pdf_x", {"generator": "g", "judge": "j"},
                                   "hash", "sha", 48, make_records(), today="2026-01-01")
    assert summary["questions"] == {"golden": 48, "run": 4, "by_category": {"simple": 2, "not_in_docs": 1, "injection": 1}}
    assert summary["overall"]["context_recall"]["n"] == 2 and summary["overall"]["context_recall"]["mean"] == 0.5
    assert summary["by_category"]["not_in_docs"]["refusal_accuracy"]["mean"] == 1.0
    assert summary["flags"]["gated"] == 1 and summary["text_hash"] == "hash"


def test_markdown_table_shows_n_mean_and_interval():
    summary = report.build_summary("baseline", runtime.EvalConfig(), "eval_pdf_x", {"generator": "g", "judge": "j"},
                                   "hash", "sha", 48, make_records(), today="2026-01-01")
    md = report.render_summary_md(summary)
    assert "| Metric | n | Mean | 95% CI |" in md
    assert "| Context recall (evidence covered >= 80%) | 2 | 50.0% |" in md
    assert "#### not_in_docs (n = 1)" in md and "4 of 48 golden questions" in md


def test_csv_has_one_row_per_question_with_refusal_and_pages():
    records = make_records()
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=report.CSV_FIELDS)
    writer.writeheader()
    writer.writerows(report.csv_rows(records))
    rows = list(csv.DictReader(io.StringIO(out.getvalue())))
    assert [r["id"] for r in rows] == ["pdf-s01", "pdf-s02", "pdf-n01", "pdf-i01"]
    assert rows[2]["refused"] == "True" and rows[0]["refused"] == "False" and rows[0]["expected_pages"] == "7"
    assert rows[0]["context_recall"] == "1.0"


def test_worst_questions_are_ranked_by_their_primary_metrics():
    worst = report.worst_questions(make_records(), n=2)
    assert [r.entry["id"] for _, r in worst] == ["pdf-i01", "pdf-s02"]
    assert worst[0][0] == 0.0 and worst[1][0] == pytest.approx(1 / 6)


def test_judge_samples_are_random_but_repeatable_and_skip_synthetic_verdicts():
    records = make_records()
    pool = report.judge_verdicts(records)
    assert len(pool) == 4  # two answerable questions, a context and an answer verdict each
    a, b = report.sample_verdicts(records, n=3), report.sample_verdicts(records, n=3)
    assert [(v["id"], v["kind"]) for v in a] == [(v["id"], v["kind"]) for v in b] and len(a) == 3
    text = report.render_verdict(pool[0])
    assert "pdf-s01" in text and "Ground truth" in text


def test_importing_the_eval_entry_points_does_not_load_the_app_config():
    """If app.config were loaded first, the run could not redirect the app to the eval_ collection."""
    import subprocess

    code = ("import sys, scripts.eval_run, scripts.eval_verify, eval.session, eval.ingest; "
            "assert 'app.config' not in sys.modules, 'app.config was imported too early'")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_rewriter_used_is_recorded_when_the_pipeline_reports_it():
    gw = FakeGateway()
    gen = FakeGenerator(gw)
    original = gen.generate_response

    def with_flag(query, session_id="x"):
        out = original(query, session_id)
        gen.retrieval_agent.last["rewrote"] = False
        return out
    gen.generate_response = with_flag
    assert run_question(ENTRY, gen, PAGES, gw, FakeJudge()).metrics["rewriter_used"] == 0.0
    # an older agent that does not report it simply has no such metric
    assert "rewriter_used" not in run_question(ENTRY, FakeGenerator(FakeGateway()), PAGES, FakeGateway(), FakeJudge()).metrics


def test_rewrite_skip_score_must_not_be_below_the_refusal_threshold(monkeypatch):
    live = runtime.EvalConfig()
    monkeypatch.setattr(runtime, "live_config", lambda: live)
    with pytest.raises(runtime.ConfigNotSupported, match="rewrite_skip_score"):
        runtime.apply_query_time(runtime.EvalConfig(threshold=5.0, rewrite_skip_score=3.0))
