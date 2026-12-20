import pytest

from app.generation.generator import ResponseGenerator

SOURCES = ["a", "b", "a"]
extract = ResponseGenerator._extract_cited_sources


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Claim [2].", ["b"]),
        ("Claim \u30102\u3011.", ["b"]),
        ("One [2] two \u30101\u3011 three [3].", ["b", "a"]),
        ("Claim [1][2].", ["a", "b"]),
        ("Out of range [9] \u30100\u3011.", []),
        ("Mismatched [1\u3011 and \u30102].", []),
        ("No citation.", []),
        ("I don't know based on the provided documents. [1]", []),
    ],
)
def test_extract_cited_sources(answer, expected):
    assert extract(answer, SOURCES) == expected
