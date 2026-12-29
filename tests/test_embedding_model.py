import subprocess
import sys
import types
from typing import ClassVar

import fastembed
import numpy as np
import pytest

from app import config
from app.embeddings import embedding_model
from app.embeddings.embedding_model import OnnxEmbeddings, get_embedding_model


class FakeTextEmbedding:
    """Stands in for fastembed.TextEmbedding: no model is downloaded."""
    instances: ClassVar[list] = []

    def __init__(self, model_name, threads=None):
        self.model_name = model_name
        self.threads = threads
        self.embedded = []
        self.query_embed_called = False
        FakeTextEmbedding.instances.append(self)

    def embed(self, documents, batch_size=256, **kwargs):
        self.embedded.append((list(documents), batch_size))
        for i, _ in enumerate(documents):
            vec = np.zeros(384, dtype=np.float32)
            vec[0], vec[1] = 3.0 * (i + 1), 4.0 * (i + 1)      # deliberately not unit length
            yield vec

    def query_embed(self, query, **kwargs):
        self.query_embed_called = True
        raise AssertionError("embed_query must not use query_embed (it can add a prefix)")


@pytest.fixture
def fake_fastembed(monkeypatch):
    FakeTextEmbedding.instances = []
    monkeypatch.setattr(fastembed, "TextEmbedding", FakeTextEmbedding)
    return FakeTextEmbedding


def test_default_backend_is_onnx_after_parity(monkeypatch):
    import importlib

    monkeypatch.delenv("EMBEDDING_BACKEND", raising=False)
    try:
        assert importlib.reload(config).EMBEDDING_BACKEND == "onnx"
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_onnx_backend_uses_the_same_model_name(fake_fastembed):
    model = get_embedding_model("onnx")

    assert isinstance(model, OnnxEmbeddings)
    assert fake_fastembed.instances[0].model_name == config.EMBEDDING_MODEL == "BAAI/bge-small-en"


def test_embed_documents_returns_normalised_384_dim_lists(fake_fastembed):
    model = get_embedding_model("onnx")

    vectors = model.embed_documents(["a", "b", "c"])

    assert len(vectors) == 3 and all(len(v) == 384 for v in vectors)
    assert all(isinstance(v, list) and isinstance(v[0], float) for v in vectors)
    assert np.allclose([np.linalg.norm(v) for v in vectors], 1.0, atol=1e-6)
    assert vectors[0][:2] == pytest.approx([0.6, 0.8], abs=1e-6)


def test_embed_query_is_one_normalised_vector_with_no_prefix(fake_fastembed):
    model = get_embedding_model("onnx")

    vector = model.embed_query("what is tf-idf?")

    inner = fake_fastembed.instances[0]
    assert inner.embedded == [(["what is tf-idf?"], 256)]       # text passed through untouched
    assert not inner.query_embed_called
    assert len(vector) == 384 and np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-6)


def test_embed_documents_passes_text_unchanged_and_uses_batch_size(fake_fastembed):
    model = get_embedding_model("onnx")

    model.embed_documents(["Document: a.pdf, page 3\n\nbody"])

    assert fake_fastembed.instances[0].embedded == [(["Document: a.pdf, page 3\n\nbody"], 256)]


def test_zero_vector_does_not_divide_by_zero():
    assert OnnxEmbeddings._normalise(np.zeros(4)) == [0.0, 0.0, 0.0, 0.0]


def test_torch_backend_is_still_available_for_rollback(monkeypatch):
    seen = {}

    def recorder(**kwargs):
        seen.update(kwargs)
        return "torch-model"

    # the torch path imports langchain_huggingface only when it is used, so the fake goes in sys.modules
    fake_module = types.ModuleType("langchain_huggingface")
    fake_module.HuggingFaceEmbeddings = recorder
    monkeypatch.setitem(sys.modules, "langchain_huggingface", fake_module)

    assert get_embedding_model("torch") == "torch-model"
    assert seen["model_name"] == "BAAI/bge-small-en"
    assert seen["encode_kwargs"] == {"normalize_embeddings": True}
    assert seen["model_kwargs"] == {"device": "cpu"}


def test_torch_backend_without_the_optional_packages_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "langchain_huggingface", None)  # makes the import fail
    with pytest.raises(RuntimeError, match="requirements-torch.txt"):
        get_embedding_model("torch")


def test_backend_comes_from_config_when_not_given(monkeypatch, fake_fastembed):
    monkeypatch.setattr(embedding_model, "EMBEDDING_BACKEND", "onnx")

    assert isinstance(get_embedding_model(), OnnxEmbeddings)


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="Unknown EMBEDDING_BACKEND 'tensorrt'"):
        get_embedding_model("tensorrt")


def test_default_backends_do_not_load_torch():
    """Importing the embedding model and the re-ranker, and building the default (onnx) re-ranker
    class, must not pull in torch: it costs hundreds of MB that a small server does not have."""
    code = (
        "import sys; import app.embeddings.embedding_model, app.reranking.reranker; "
        "print('torch' in sys.modules, 'sentence_transformers' in sys.modules, "
        "'langchain_huggingface' in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=config.PROJECT_ROOT, check=True)
    assert result.stdout.strip().splitlines()[-1] == "False False False"
