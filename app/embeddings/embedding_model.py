import numpy as np

from app.config import EMBEDDING_BACKEND, EMBEDDING_MODEL

BACKENDS = ("torch", "onnx")


class OnnxEmbeddings:
    """BAAI/bge-small-en through fastembed's ONNX runtime, exposing the same
    embed_documents / embed_query interface as the torch path. Vectors are
    L2-normalised, and queries get no extra prefix -- the same behaviour as
    HuggingFaceEmbeddings with normalize_embeddings=True."""

    def __init__(self, model_name, threads=None, batch_size=256):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name, threads=threads)
        self._batch_size = batch_size

    @staticmethod
    def _normalise(vector):
        vector = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(vector)
        return (vector / norm if norm else vector).tolist()

    def embed_documents(self, texts):
        return [self._normalise(v) for v in self._model.embed(list(texts), batch_size=self._batch_size)]

    def embed_query(self, text):
        # embed(), not query_embed(): some fastembed models prepend a query
        # prefix there, which would differ from the torch path.
        return self._normalise(next(iter(self._model.embed([text]))))


def get_embedding_model(backend=None):
    backend = (backend or EMBEDDING_BACKEND).lower()

    if backend == "torch":
        # Imported only here: importing langchain_huggingface loads torch, which costs a lot of memory
        # and is not needed by the default onnx backend.
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as error:
            raise RuntimeError(
                "EMBEDDING_BACKEND=torch needs langchain-huggingface and sentence-transformers. Install them "
                "with 'pip install -r requirements-torch.txt', or use EMBEDDING_BACKEND=onnx."
            ) from error

        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
    if backend == "onnx":
        return OnnxEmbeddings(EMBEDDING_MODEL)

    raise ValueError(f"Unknown EMBEDDING_BACKEND '{backend}'. Use one of: {', '.join(BACKENDS)}.")
