"""Checks that Qdrant Cloud is reachable and configured correctly.

Usage:
    python -m scripts.check_qdrant
"""
from app.config import QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION
from app.vectordb.vector_store import VectorStoreManager


def main():
    if not QDRANT_URL or not QDRANT_API_KEY:
        print(
            "QDRANT_URL and/or QDRANT_API_KEY are not set.\n"
            "Add them to your .env file (see .env.example), then re-run this script."
        )
        raise SystemExit(1)

    try:
        VectorStoreManager.ensure_collection()
        chunk_count = VectorStoreManager.count()
    except Exception as e:
        print(f"Could not connect to Qdrant: {e}")
        raise SystemExit(1)

    print(f"Collection: {QDRANT_COLLECTION}")
    print(f"Chunks stored: {chunk_count}")
    print("Qdrant connection OK")


if __name__ == "__main__":
    main()
