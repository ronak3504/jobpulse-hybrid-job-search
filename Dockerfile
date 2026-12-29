# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder
ARG INSTALL_MINILM=0
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH HF_HOME=/opt/hf
COPY requirements.txt requirements-minilm.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# INSTALL_MINILM=1 adds torch and bakes the weights in, so the container still runs offline.
RUN mkdir -p /opt/hf && if [ "$INSTALL_MINILM" = "1" ]; then \
      pip install --no-cache-dir -r requirements-minilm.txt && \
      python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"; \
    fi
COPY src ./src
RUN python -m src.retrieval.dataset --count 10000 --out /build/data/jobs_10k.jsonl

FROM python:3.12-slim AS runtime
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf /opt/hf
COPY src ./src
COPY web ./web
COPY data ./data
COPY LICENSE ./
COPY --from=builder /build/data/jobs_10k.jsonl ./data/jobs_10k.jsonl
RUN mkdir -p results .cache && chown app:app results .cache
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf HF_HUB_OFFLINE=1 \
    EMBEDDING_PROVIDER=local-hash LLM_PROVIDER=stub
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=3 \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
