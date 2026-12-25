"""Citation markers in generated answers: [1] and the full-width 【1】 the model often writes instead."""
import pytest

from app.generation.generator import CITATION_PATTERN, ResponseGenerator

SOURCES = ["https://a.example/page", "book.pdf", "book.pdf"]
PAGES = [None, 12, 40]


@pytest.mark.parametrize("answer", [
    "It is a shortcut [2].",
    "It is a shortcut \u30102\u3011.",
    "It is a shortcut [2][3].",
    "It is a shortcut \u30102\u3011\u30103\u3011.",
])
def test_both_bracket_styles_are_recognised(answer):
    assert CITATION_PATTERN.findall(answer)
    assert ResponseGenerator._extract_cited_sources(answer, SOURCES) == ["book.pdf"]


def test_citations_carry_source_and_page_for_full_width_markers():
    answer = "Skip pointers jump ahead \u30102\u3011 and are built per list \u30103\u3011, see also \u30101\u3011."
    assert ResponseGenerator._extract_citations(answer, SOURCES, PAGES) == [
        {"n": 2, "source": "book.pdf", "page": 12},
        {"n": 3, "source": "book.pdf", "page": 40},
        {"n": 1, "source": "https://a.example/page", "page": None},
    ]
    assert ResponseGenerator._extract_cited_sources(answer, SOURCES) == ["book.pdf", "https://a.example/page"]


def test_mixed_styles_and_repeats_are_counted_once():
    answer = "A [1], again \u30101\u3011, and B \u30103\u3011."
    assert [c["n"] for c in ResponseGenerator._extract_citations(answer, SOURCES, PAGES)] == [1, 3]


@pytest.mark.parametrize("answer", ["No markers here.", "A list item (1) or an array a[x] or year 2009.", "Out of range [9] and \u30100\u3011."])
def test_no_valid_marker_means_no_sources_or_citations(answer):
    assert ResponseGenerator._extract_cited_sources(answer, SOURCES) == []
    assert ResponseGenerator._extract_citations(answer, SOURCES, PAGES) == []


def test_dont_know_answers_never_cite():
    answer = "I don't know based on the provided documents. \u30101\u3011"
    assert ResponseGenerator._extract_cited_sources(answer, SOURCES) == []
    assert ResponseGenerator._extract_citations(answer, SOURCES, PAGES) == []
