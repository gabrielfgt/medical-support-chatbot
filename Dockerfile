# =============================================================================
# Dockerfile — medical-support-chatbot (Streamlit + LangGraph)
#
# Imagem multi-stage usando uv para resolução rápida das deps.
# Não inclui Ollama — o container fala com o Ollama do *host* (Mac/Linux) via
# `host.docker.internal:11434`. Em Linux puro, ver `docker-compose.yml` para
# habilitar a alternativa em que o Ollama também sobe num container.
# =============================================================================

FROM ghcr.io/astral-sh/uv:0.8.18-python3.11-bookworm-slim AS builder

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_INSTALLER_METADATA=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app

# Instala apenas as deps primeiro (cache amigável).
COPY pyproject.toml README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv --python 3.11 && \
    uv pip install --python /opt/venv/bin/python \
        --no-deps \
        hatchling

# Copia o código e instala o projeto. Sem extra "mlx" — fine-tuning roda fora.
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/venv/bin/python -e .

# -----------------------------------------------------------------------------
# Imagem final — sem uv, só o venv pronto.
# -----------------------------------------------------------------------------
FROM python:3.11-slim-bookworm AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    OLLAMA_BASE_URL=http://host.docker.internal:11434 \
    SQLITE_PATH=/app/data/medical.db \
    CHROMA_PERSIST_DIR=/app/data/chroma_db \
    LOG_DIR=/app/data/logs \
    FT_DATA_DIR=/app/data/dataset/processed

# libsqlite3 vem default; precisamos só do curl pra healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Venv pré-construído + código.
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app /app

# Diretório persistente para DB/Chroma/logs (montado como volume).
RUN mkdir -p /app/data /app/data/logs /app/data/chroma_db /app/data/dataset/raw \
    && chmod +x /app/docker-entrypoint.sh

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["streamlit", "run", "streamlit_app.py"]
