FROM python:3.11-slim

# PYTHONUNBUFFERED: messages appear in the host's log page at once.
# The model folders are fixed places inside the image, so the models downloaded below are found again.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/huggingface \
    FASTEMBED_CACHE_PATH=/models/fastembed

WORKDIR /app

# 1. The CPU-only build of torch (a server has no graphics card, and the default Linux build
#    brings several GB of GPU libraries). Same version as the one the tests ran with.
ARG TORCH_VERSION=2.11.0
RUN pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu

# 2. The other packages. This layer is only rebuilt when requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# 3. A normal user instead of root, with the only two folders the app writes to.
RUN useradd --create-home app \
    && mkdir -p /models /app/logs /app/.cache \
    && chown -R app:app /models /app/logs /app/.cache
USER app

# 4. Download the three models now, while the image is built, so they are part of the image.
#    Otherwise every restart of a free server would download them again before answering.
#    RERANKER_MODEL is only for the optional RERANKER_BACKEND=torch rollback.
#    The names must match app/config.py and app/vectordb/vector_store.py
#    (tests/test_dockerfile.py checks this).
ARG EMBEDDING_MODEL=BAAI/bge-small-en
ARG SPARSE_MODEL=Qdrant/bm25
ARG RERANKER_ONNX_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
ARG RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RUN python -c "import sys; \
from fastembed import SparseTextEmbedding, TextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
from sentence_transformers import CrossEncoder; \
TextEmbedding(sys.argv[1]); SparseTextEmbedding(sys.argv[2]); TextCrossEncoder(sys.argv[3]); CrossEncoder(sys.argv[4])" \
    "${EMBEDDING_MODEL}" "${SPARSE_MODEL}" "${RERANKER_ONNX_MODEL}" "${RERANKER_MODEL}"

# From here on the models are never downloaded: they are read from /models.
ENV HF_HUB_OFFLINE=1

# 5. Only the backend's own code (not the frontend, tests or evaluation files).
COPY --chown=app:app app ./app
COPY --chown=app:app api ./api

EXPOSE 8000

CMD ["python", "-m", "api.main_api"]
