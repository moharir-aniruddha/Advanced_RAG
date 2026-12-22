"""Freezes the cleaned per-page text of the evaluation PDF.

The text comes from the app's real PDF loader, so evaluation evidence offsets
refer to exactly what the app ingests. It is stored under eval/cache (not
committed) together with a hash; the committed dataset records that hash, and
the validator refuses to run against text that no longer matches it.

    python -m eval.pdf_text freeze "path/to/book.pdf"
"""
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path


EVAL_DIR = Path(__file__).resolve().parent
FROZEN_PATH = EVAL_DIR / "cache" / "pdf" / "manning_pages.json"


@dataclass
class FrozenText:
    source: str
    pdf_sha256: str
    loader_version: str
    text_hash: str
    pages: dict  # page number (1-based PDF page) -> cleaned text of that page


def compute_text_hash(pages):
    """sha256 over the page numbers and texts, in page order."""
    digest = hashlib.sha256()
    for page in sorted(pages):
        digest.update(f"{page}\t{pages[page]}\n".encode("utf-8"))
    return digest.hexdigest()


def extract_pages(pdf_bytes, filename):
    # Imported here, not at module level: importing the app loads app.config, which must not
    # happen before eval.runtime.activate() has selected the eval collection.
    from app.ingestion.pdf_loader import PDFDocumentLoader

    docs = PDFDocumentLoader.load_pdf(pdf_bytes, filename)
    return {doc.metadata["page"]: doc.page_content for doc in docs}


def freeze(pdf_path, out_path=FROZEN_PATH):
    from app.ingestion.pdf_loader import PDF_LOADER_VERSION, PDFDocumentLoader

    pdf_path = Path(pdf_path)
    pdf_bytes = pdf_path.read_bytes()
    pages = extract_pages(pdf_bytes, pdf_path.name)
    frozen = FrozenText(
        source=PDFDocumentLoader.sanitize_filename(pdf_path.name),
        pdf_sha256=hashlib.sha256(pdf_bytes).hexdigest(),
        loader_version=PDF_LOADER_VERSION,
        text_hash=compute_text_hash(pages),
        pages=pages,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "source": frozen.source,
                "pdf_sha256": frozen.pdf_sha256,
                "loader_version": frozen.loader_version,
                "text_hash": frozen.text_hash,
                "pages": {str(p): t for p, t in sorted(pages.items())},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return frozen


def load_frozen(path=FROZEN_PATH):
    """Loads the frozen text and checks it still matches its own stored hash."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pages = {int(p): t for p, t in data["pages"].items()}
    if compute_text_hash(pages) != data["text_hash"]:
        raise ValueError(f"{path} was modified after freezing (stored hash does not match its text).")
    return FrozenText(
        source=data["source"],
        pdf_sha256=data["pdf_sha256"],
        loader_version=data["loader_version"],
        text_hash=data["text_hash"],
        pages=pages,
    )


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "freeze":
        raise SystemExit('usage: python -m eval.pdf_text freeze "path/to/book.pdf"')
    result = freeze(sys.argv[2])
    chars = sum(len(t) for t in result.pages.values())
    print(f"Froze {len(result.pages)} pages, {chars} characters; text_hash={result.text_hash}")
    print(f"pdf_sha256={result.pdf_sha256}  loader_version={result.loader_version}")
