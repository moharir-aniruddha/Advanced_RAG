FROM python:3.11-slim

# PYTHONUNBUFFERED: messages appear in the host's log page at once.
# The model folders are fixed places inside the image, so the models downloaded below are found again.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/huggingface \
    FASTEMBED_CACHE_PATH=/models/fastembed

WORKDIR /app

# 1. The packages. torch is deliberately not installed: the models run on ONNX, and torch alone
#    would add hundreds of MB of memory. This layer is only rebuilt when requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2. A normal user instead of root, with the only two folders the app writes to.
RUN useradd --create-home app \
    && mkdir -p /models /app/logs /app/.cache \
    && chown -R app:app /models /app/logs /app/.cache
USER app

# 3. Download the three models now, while the image is built, so they are part of the image.
#    Otherwise every restart of a free server would download them again before answering.
#    The names must match app/config.py and app/vectordb/vector_store.py
#    (tests/test_dockerfile.py checks this).
ARG EMBEDDING_MODEL=BAAI/bge-small-en
ARG SPARSE_MODEL=Qdrant/bm25
ARG RERANKER_ONNX_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
RUN python -c "import sys; \
from fastembed import SparseTextEmbedding, TextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding(sys.argv[1]); SparseTextEmbedding(sys.argv[2]); TextCrossEncoder(sys.argv[3])" \
    "${EMBEDDING_MODEL}" "${SPARSE_MODEL}" "${RERANKER_ONNX_MODEL}"

# From here on the models are never downloaded: they are read from /models.
ENV HF_HUB_OFFLINE=1

# 4. Only the backend's own code (not the frontend, tests or evaluation files).
COPY --chown=app:app app ./app
COPY --chown=app:app api ./api

EXPOSE 8000

CMD ["python", "-m", "api.main_api"]
