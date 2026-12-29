"""The re-ranker backend switch. Fakes only: no models, no network."""
import sys
import types
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from app.reranking import reranker as reranker_module
from app.reranking.reranker import OnnxCrossEncoder, Reranker, get_cross_encoder


def install_fake_fastembed(monkeypatch, scores_for):
    """Puts a fake fastembed.rerank.cross_encoder.TextCrossEncoder in place."""
    created = {}

    class FakeTextCrossEncoder:
        def __init__(self, model_name, threads=None):
            created["model_name"] = model_name

        def rerank_pairs(self, pairs, batch_size=64):
            created["pairs"] = list(pairs)
            return iter(scores_for(created["pairs"]))

    module = types.ModuleType("fastembed.rerank.cross_encoder")
    module.TextCrossEncoder = FakeTextCrossEncoder
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", module)
    return created


def test_onnx_backend_is_the_default_and_uses_the_onnx_model_name(monkeypatch):
    created = install_fake_fastembed(monkeypatch, lambda pairs: [0.0] * len(pairs))
    monkeypatch.setattr(reranker_module, "RERANKER_BACKEND", "onnx")
    assert isinstance(get_cross_encoder(), OnnxCrossEncoder)
    assert created["model_name"] == reranker_module.RERANKER_ONNX_MODEL


def test_predict_returns_one_plain_float_per_pair_in_order(monkeypatch):
    install_fake_fastembed(monkeypatch, lambda pairs: [float(len(text)) for _, text in pairs])
    model = OnnxCrossEncoder("any")
    scores = model.predict([("q", "aaa"), ("q", "a"), ("q2", "aa")])
    assert scores == [3.0, 1.0, 2.0]
    assert all(type(score) is float for score in scores)


def test_torch_backend_builds_a_sentence_transformers_cross_encoder(monkeypatch):
    fake = MagicMock()
    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = fake
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    assert get_cross_encoder("torch") is fake.return_value
    fake.assert_called_once_with(reranker_module.RERANKER_MODEL)


def test_torch_backend_without_the_optional_packages_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # makes the import fail
    with pytest.raises(RuntimeError, match="requirements-torch.txt"):
        get_cross_encoder("torch")


def test_unknown_backend_is_refused():
    with pytest.raises(ValueError, match="RERANKER_BACKEND"):
        get_cross_encoder("magic")


def test_onnx_backend_never_imports_sentence_transformers(monkeypatch):
    install_fake_fastembed(monkeypatch, lambda pairs: [0.0] * len(pairs))
    monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)
    get_cross_encoder("onnx")
    assert "sentence_transformers" not in sys.modules


def test_rerank_keeps_the_best_score_per_document_and_sorts(monkeypatch):
    # scores depend on the query and text so the "best query wins" logic is exercised
    table = {("q1", "alpha"): 1.0, ("q2", "alpha"): 5.0, ("q1", "beta"): 9.0, ("q2", "beta"): -2.0}
    install_fake_fastembed(monkeypatch, lambda pairs: [table[p] for p in pairs])
    monkeypatch.setattr(reranker_module, "RERANKER_BACKEND", "onnx")
    ranked = Reranker().rerank(["q1", "q2"], [Document(page_content="alpha"), Document(page_content="beta")])
    assert [(doc.page_content, score) for doc, score in ranked] == [("beta", 9.0), ("alpha", 5.0)]
