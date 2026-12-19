"""Manual end-to-end smoke test: ingests a few URLs, then asks sample questions
and prints the answers/sources so the pipeline can be eyeballed.

Usage:
    python -m scripts.smoke_test
    python -m scripts.smoke_test --reset   # wipe the vector store and memory first
"""
import argparse

from app.main import ingest_urls, chat, clear_data

TEST_URLS = [
    "https://en.wikipedia.org/wiki/Large_language_model",
    "https://www.ibm.com/topics/artificial-intelligence",
    "https://docs.python.org/3/tutorial/introduction.html"
]

TEST_QUESTIONS = [
    ("Wikipedia Domain", "What are LLMs?"),
    ("IBM Domain", "How does IBM explain AI?"),
    ("Python Domain", "What can Python do as a calculator?"),
    ("Cross-Document Synthesis", "Based on all sources, how is the relationship between AI and LLMs described?"),
]


def print_result(label, result):
    print(f"\n--- {label} ---")
    print(f"Answer: {result.get('answer')}")
    print(f"Sources: {result.get('sources')}")


def main():
    parser = argparse.ArgumentParser(description="Run a manual smoke test against the RAG pipeline.")
    parser.add_argument("--reset", action="store_true", help="Clear the existing vector store and memory first.")
    args = parser.parse_args()

    if args.reset:
        clear_data()

    print("\n--- INGESTING 3 DOMAINS ---\n")
    ingest_urls(TEST_URLS)

    for label, question in TEST_QUESTIONS:
        result = chat(question)
        print_result(f"TEST: {label}", result)


if __name__ == "__main__":
    main()
