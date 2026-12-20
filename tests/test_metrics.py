from eval import pipeline
from eval.metrics import bootstrap_interval, coverage, merge, score_question


def test_adjacent_chunks_are_merged_before_measuring_coverage():
    halves = [("a", 0, 50), ("a", 50, 100)]

    assert merge(halves + [("b", 0, 10)]) == [("a", 0, 100), ("b", 0, 10)]
    assert coverage(("a", 40, 60), halves) == 1.0
    assert coverage(("b", 40, 60), halves) == 0.0


def test_hit_needs_80_percent_of_the_span():
    evidence = [("a", 0, 100)]

    assert score_question(evidence, [[("a", 0, 79)]])["recall"] == 0.0
    assert score_question(evidence, [[("a", 0, 80)]])["recall"] == 1.0


def test_multi_part_scores():
    evidence = [("a", 0, 10), ("b", 0, 10)]

    result = score_question(evidence, [[("c", 0, 10)], [("a", 0, 10)]])

    assert (result["recall"], result["all_found"], result["hit"], result["mrr"]) == (0.5, 0.0, 1.0, 0.5)
    assert result["source_recall"] == 0.5


def test_rerank_scores_are_computed_once(tmp_path):
    calls = []

    class Model:
        def predict(self, pairs):
            calls.append(list(pairs))
            return [1.0] * len(pairs)

    cached = pipeline.CachedScores(Model(), tmp_path / "s.pkl")
    cached.predict([("q", "a"), ("q", "a"), ("q", "b")])
    cached.save()
    again = pipeline.CachedScores(Model(), tmp_path / "s.pkl")

    assert again.predict([("q", "b"), ("q", "a")]) == [1.0, 1.0]
    assert calls == [[("q", "a"), ("q", "b")]]


def test_interval_of_identical_results_is_zero():
    assert bootstrap_interval([0.0] * 20) == (0.0, 0.0)


def test_chunk_offsets_point_at_the_chunk_text(monkeypatch):
    for name in ("CHUNK_SIZE", "CHUNK_OVERLAP", "CONTEXT_HEADER_ENABLED"):
        monkeypatch.setattr(pipeline.chunker, name, getattr(pipeline.chunker, name))
    text = " ".join(["same words again"] * 60)

    for header in (True, False):
        chunks = pipeline.chunk_page("u", text, 100, 20, header)
        assert all(c.page_content.endswith(text[c.metadata["start"]:c.metadata["end"]]) for c in chunks)
        assert chunks[-1].metadata["end"] == len(text)
