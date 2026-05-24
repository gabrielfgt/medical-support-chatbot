#!/bin/sh
# Entrypoint: prepara dados na primeira execução (se ainda não estão lá) e
# depois executa o comando padrão (streamlit run …).
#
# Idempotente:
#   - seed só roda se o DB não existir;
#   - ingest do RAG só roda se o diretório Chroma estiver vazio;
#   - prepare-ft só roda se train.jsonl ainda não existir.
#
# Variáveis controlam o que pular:
#   SKIP_SEED=1, SKIP_INGEST=1, SKIP_PREPARE_FT=1.
set -eu

cd /app

if [ -z "${SKIP_SEED:-}" ] && [ ! -f "${SQLITE_PATH:-/app/data/medical.db}" ]; then
    echo "[entrypoint] Rodando seed do SQLite…"
    python -m db.seed
fi

if [ -z "${SKIP_PREPARE_FT:-}" ] && [ ! -f "${FT_DATA_DIR:-/app/data/dataset/processed}/train.jsonl" ]; then
    echo "[entrypoint] Preparando JSONL de fine-tuning (offline-friendly)…"
    python -m finetuning.prepare_data || \
        echo "[entrypoint] prepare-ft falhou (sem rede?) — siga sem; pode rodar depois com 'python -m finetuning.prepare_data'."
fi

if [ -z "${SKIP_INGEST:-}" ] && [ -z "$(ls -A "${CHROMA_PERSIST_DIR:-/app/data/chroma_db}" 2>/dev/null)" ]; then
    echo "[entrypoint] Construindo índice Chroma (Ollama em ${OLLAMA_BASE_URL})…"
    python -m rag.ingest || \
        echo "[entrypoint] ingest falhou — verifique se 'ollama pull nomic-embed-text' já foi executado no host. A UI continua usável (página Validação permite reexecutar)."
fi

exec "$@"
