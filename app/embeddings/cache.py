import hashlib
import sqlite3
import threading
from pathlib import Path

import numpy as np

from app.observability.logger import logger

SQLITE_MAX_VARIABLES = 500


def make_key(model_name, backend, text):
    """sha256 over model, backend and the exact text that is embedded (for
    chunks that includes the context header)."""
    digest = hashlib.sha256()
    for part in (model_name, backend, text):
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


class EmbeddingCache:
    """Persistent store of float32 dense vectors in a local SQLite file."""

    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vec BLOB NOT NULL)"
        )
        self._db.commit()

    def get_many(self, keys):
        keys = list(keys)
        found = {}
        with self._lock:
            for start in range(0, len(keys), SQLITE_MAX_VARIABLES):
                batch = keys[start:start + SQLITE_MAX_VARIABLES]
                marks = ",".join("?" * len(batch))
                rows = self._db.execute(
                    f"SELECT key, vec FROM vectors WHERE key IN ({marks})", batch
                ).fetchall()
                for key, blob in rows:
                    found[key] = np.frombuffer(blob, dtype=np.float32).tolist()
        return found

    def put_many(self, items):
        """items: {key: vector}. Vectors are stored as float32."""
        rows = [(key, np.asarray(vec, dtype=np.float32).tobytes()) for key, vec in items.items()]
        with self._lock:
            self._db.executemany("INSERT OR REPLACE INTO vectors (key, vec) VALUES (?, ?)", rows)
            self._db.commit()

    def close(self):
        with self._lock:
            self._db.close()


class CachedEmbeddings:
    """Wraps an embeddings object (embed_documents / embed_query). Documents
    already in the cache are not embedded again; only the misses go to the
    wrapped model, in one call, and each distinct text is embedded once.
    Queries pass straight through."""

    def __init__(self, inner, model_name, backend, cache):
        self._inner = inner
        self._model_name = model_name
        self._backend = backend
        self._cache = cache
        self.hits = 0
        self.misses = 0

    def embed_documents(self, texts):
        texts = list(texts)
        keys = [make_key(self._model_name, self._backend, t) for t in texts]
        vectors = self._cache.get_many(set(keys))

        missing = {}
        for key, text in zip(keys, texts):
            if key not in vectors:
                missing.setdefault(key, text)

        if missing:
            computed = self._inner.embed_documents(list(missing.values()))
            fresh = {
                key: np.asarray(vec, dtype=np.float32).tolist()
                for key, vec in zip(missing, computed)
            }
            self._cache.put_many(fresh)
            vectors.update(fresh)

        hits = sum(1 for key in keys if key not in missing)
        self.hits += hits
        self.misses += len(keys) - hits
        logger.info(f"Embedding cache: {hits} hit(s), {len(keys) - hits} miss(es) in this call.")

        return [vectors[key] for key in keys]

    def embed_query(self, text):
        return self._inner.embed_query(text)
