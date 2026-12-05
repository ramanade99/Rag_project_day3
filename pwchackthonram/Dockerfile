# syntax=docker/dockerfile:1
# Build:  docker build -t hcgrag:latest --build-arg WITH_BGE=true .
# WITH_BGE=true bakes BAAI/bge-base-en-v1.5 into the image (no runtime download; ~2 GB). false -> hash embedder fallback.
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/opt/hf TIKTOKEN_CACHE_DIR=/opt/tiktoken
ARG WITH_BGE=true
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --upgrade pip \
 && pip install ".[azure]" \
 && if [ "$WITH_BGE" = "true" ]; then pip install ".[bge]" --extra-index-url https://download.pytorch.org/whl/cpu \
      && python -c "from sentence_transformers import SentenceTransformer as S; S('BAAI/bge-base-en-v1.5')"; fi \
 && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
COPY data ./data
RUN useradd --system --uid 10001 --home /app app && mkdir -p /app/var && chown -R app /app /opt
USER app
ENV HCG_DATA_DIR=/app/var HCG_CORPUS_DIR=/app/data/corpus HCG_TERMINOLOGY_PATH=/app/data/terminology.json \
    PORT=8000 WEB_CONCURRENCY=2
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,os;urllib.request.urlopen('http://127.0.0.1:%s/healthz'%os.environ.get('PORT','8000'),timeout=2)"
CMD ["python", "-m", "hcgrag.api"]
