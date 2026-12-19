import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from typing import List, Optional, Tuple
from urllib.parse import urljoin

from app.config import MAX_PAGE_BYTES
from app.ingestion.url_validator import validate_url

MAX_REDIRECTS = 3
REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


class WebDocumentLoader:

    @staticmethod
    def _fetch(url: str) -> requests.Response:
        """Fetches a URL, validating the host before every request -- including
        after each redirect hop, since a redirect can point anywhere. Redirects
        are followed manually (instead of via requests' allow_redirects=True)
        so each hop gets validated before it's requested."""
        current_url = url

        for _ in range(MAX_REDIRECTS + 1):
            validate_url(current_url)

            response = requests.get(
                current_url,
                headers=HEADERS,
                timeout=15,
                stream=True,
                allow_redirects=False,
            )

            if response.status_code in REDIRECT_STATUS_CODES and "Location" in response.headers:
                location = response.headers["Location"]
                response.close()
                current_url = urljoin(current_url, location)
                continue

            response.raise_for_status()
            return response

        raise ValueError(f"Too many redirects (> {MAX_REDIRECTS}) while fetching '{url}'")

    @staticmethod
    def _read_capped(response: requests.Response) -> bytes:
        """Streams the response body, aborting once MAX_PAGE_BYTES is exceeded
        instead of buffering an unbounded amount of data in memory."""
        total = 0
        chunks = []
        for chunk in response.iter_content(chunk_size=8192):
            if not chunk:
                continue
            total += len(chunk)
            if total > MAX_PAGE_BYTES:
                response.close()
                raise ValueError(
                    f"Page exceeded the {MAX_PAGE_BYTES}-byte limit while downloading '{response.url}'"
                )
            chunks.append(chunk)

        return b"".join(chunks)

    @staticmethod
    def load_url(url: str) -> Tuple[List[Document], Optional[str]]:
        """Returns (documents, failure_reason). failure_reason is None on success,
        otherwise a human-readable string explaining why the URL was skipped."""
        try:
            response = WebDocumentLoader._fetch(url)
            raw_bytes = WebDocumentLoader._read_capped(response)

            # Pass raw bytes so BeautifulSoup/UnicodeDammit handles encoding
            # detection instead of guessing from headers.
            soup = BeautifulSoup(raw_bytes, "html.parser")

            for tag in soup(["script", "style"]):
                tag.extract()

            text = soup.get_text(separator=" ", strip=True)
            if not text:
                return [], f"No extractable text content found at '{url}'"

            return [
                Document(
                    page_content=text,
                    metadata={"source": url}  # Metadata is crucial for cross-document Q&A
                )
            ], None
        except Exception as e:
            print(f"\nLoader Error for {url}: {e}")
            return [], str(e)

    @staticmethod
    def load_multiple_urls(urls: List[str]):
        """Processes a list of URLs and aggregates the documents.

        Returns (documents, failed), where failed is a list of
        {"url": ..., "reason": ...} dicts for every URL that could not be
        loaded.
        """
        all_documents = []
        failed = []
        for url in urls:
            print(f"Loading: {url}")
            docs, reason = WebDocumentLoader.load_url(url)
            if reason:
                failed.append({"url": url, "reason": reason})
            all_documents.extend(docs)
        return all_documents, failed
