# medical-support-chatbot
## Assistente Médico com Fine-tuning + LangGraph

Projeto que entrega:

1. **Pipeline de fine-tuning** de uma LLM open-source (Gemma 3n E2B, via MLX-LM) com dados clínicos do **PubMedQA** (`pqa_labeled`, 1k expert-labeled), com anonimização, curadoria e split estratificado.
2. **Agente médico** construído em **LangChain + LangGraph** que:
   - Consulta uma **base estruturada** (SQLite) com prontuários sintéticos.
   - Faz **RAG** sobre contextos clínicos do PubMedQA (Chroma + embeddings Ollama).
   - Aplica **guardrails determinísticos**: nunca prescreve, exige citações, eleva alertas em emergências.
   - Registra **logs de auditoria** e **traces** completos em JSONL.
3. **Modularização** completa em Python, testes (`pytest`) cobrindo guardrails, tools, grafo e preparação de dados.

---

## Requisitos

- macOS / Linux
- Python 3.11+ (3.13 não-suportado por dependências; usar `uv venv --python 3.11`)
- [`uv`](https://github.com/astral-sh/uv) (`brew install uv`)
- [Ollama](https://ollama.com) rodando local com:
  - `gemma4:e2b` (ou outro modelo equivalente — configurável via `.env`)
  - `nomic-embed-text` (`ollama pull nomic-embed-text`)
- *Opcional, apenas para executar o FT:* `uv sync --extra mlx` em host Apple Silicon com ≥16GB de RAM.

---

## Setup rápido

> O container roda Streamlit + agente; o **Ollama fica no host**.

```bash
git clone <repo>
cd medical-support-chatbot

# 1. No host: Ollama com modelos baixados.
ollama serve &
ollama pull gemma4:e2b
ollama pull bge-m3              # embeddings multilíngues (pt-BR ↔ EN)

# 2. Subir o app.
docker compose up --build
# Na primeira execução, o entrypoint faz: seed do SQLite + prepare-ft +
# ingest do Chroma. Volumes persistem entre reinícios.

# 3. Abrir o frontend.
open http://localhost:8501
```

Variáveis úteis (export antes de subir, ou editar no compose):
- `OLLAMA_MODEL=gemma4-medical` para apontar para o modelo pós-FT.
- `SKIP_INGEST=1` se já existir `chroma_db` populado no volume.

---

## Estrutura

```
medical-support-chatbot/
├── pyproject.toml             # versões pinadas
├── .env.example
├── app.py                     # CLI Typer: seed | prepare-ft | ingest-rag | show-patient | chat
├── streamlit_app.py           # frontend (Chat / Pacientes / Validação / Auditoria)
├── ft_pipeline.ipynb          # notebook do fine-tuning
├── Dockerfile                 # imagem slim (uv multi-stage)
├── docker-compose.yml         # app + (opcional) ollama; volume persistente
├── docker-entrypoint.sh       # seed/prepare-ft/ingest idempotentes na 1ª subida
│
├── dataset/                   # raw/ (PubMedQA original) + processed/ (JSONL para MLX-LM)
├── finetuning/                # prepare_data | train_lora | fuse_adapter | evaluate | lora_config.yaml
├── rag/                       # ingest | retriever (Chroma + nomic-embed-text)
├── db/                        # schema.sql | seed.py | queries.py
├── agent/                     # state | llm | tools | guardrails | prompts | nodes | graph
├── audit/                     # logger.py
├── tests/                     # 20 testes cobrindo guardrails, tools, grafo, preparação, logger
├── chroma_db/                 # persistência do vector store
└── logs/                      # audit-*.jsonl + traces-*.jsonl
```

## Frontend Streamlit

`streamlit run streamlit_app.py` (ou `docker compose up`) abre uma UI com 4 páginas:

- **Chat** — seleciona paciente, faz a pergunta, exibe a resposta com citações, *flags* de segurança, alertas criados e contextos RAG recuperados (com PMID + score).
- **Pacientes** — inspeciona dados estruturados (cadastro, exames pendentes, prescrições, alertas).
- **Validação** — health-check em tempo real de **SQLite / Ollama / Chroma**, botões para *rodar seed* e *reindexar RAG*
- **Auditoria** — leitura ao vivo dos JSONL `audit-*` e `traces-*` do dia, com filtro por `run_id`.

---

## Fluxo do agente (LangGraph)

```
START
  ▼
intake           → normaliza patient_id, registra run_id
  ▼
fetch_patient    → SELECT em patients
  ▼
check_exams      → SELECT em exams (pending, críticos primeiro) + prescriptions
  ▼
translate_query  → (opcional, RAG_TRANSLATE_QUERIES=1) traduz query pt→en p/ RAG
  ▼
retrieve_kb      → Chroma similarity_search + dedupe por PMID (k=4)
  ▼
reason_llm       → ChatOllama(gemma4:e2b) com system+patient+contextos
  ▼
safety_guard    → checa: prescrição direta, dose numérica, diagnóstico definitivo,
                  emergência, ausência de citação
  │
  ├── unsafe? ──► refuse_and_escalate ─► END
  │
  ▼ safe?
format_response → anexa "Fontes: PMID:..." + disclaimer
  │
  ├── crítico? ──► emit_alert (INSERT em alerts) ─► END
  │
  ▼ não-crítico
END
```

Cada nó loga `start`/`end` em `logs/audit-YYYYMMDD.jsonl` com `run_id`, `latency_ms` e métricas; prompts/respostas completos vão para `logs/traces-YYYYMMDD.jsonl` (separado para facilitar controle de acesso/retenção).

---

## Segurança e validação

Implementadas em `agent/guardrails.py` (regex/heurística determinística, auditável):

| Regra | Ação |
|---|---|
| Prescrição direta com dose numérica (`prescreva ... 500mg`) | **Recusa** + escalonamento humano |
| Linguagem de diagnóstico definitivo (`você tem ...`) | Marca flag (re-escrita opcional) |
| Falta de citações (PMID) no rascunho | Marca flag, citações injetadas via RAG |
| Palavras-chave de emergência (dor torácica, AVC, sepse...) | Cria `alerts.severity = critical` |
| Exame pendente marcado `critical=1` | Cria `alerts.severity = high` |
| Toda resposta válida | Recebe disclaimer: *"exige validação médica"* |

Tools de DB (`db/queries.py`) **nunca aceitam SQL livre** — só placeholders `?`. Camada anti-injeção mesmo contra prompts adversariais.

---

## Fine-tuning

Detalhes completos em [`finetuning/README.md`](finetuning/README.md).

**Local (sem GPU):**

```bash
python -m finetuning.prepare_data            # gera JSONL
python -m finetuning.train_lora              # imprime comando (dry-run)
python -m finetuning.fuse_adapter            # imprime comando (dry-run)
python -m finetuning.evaluate --backend ollama --model gemma4:e2b --limit 20 \
    --out logs/eval_baseline.json
```

**Em host com Apple Silicon 16GB+ (ou GPU):**

```bash
uv sync --extra mlx
python -m finetuning.train_lora --run
python -m finetuning.fuse_adapter --run --gguf
ollama create gemma4-medical -f Modelfile
# atualizar .env:  OLLAMA_MODEL=gemma4-medical
python -m finetuning.evaluate --backend ollama --model gemma4-medical \
    --out logs/eval_finetuned.json
```

Métricas: `accuracy` + `macro-F1` da decisão (`yes`/`no`/`maybe`) e **ROUGE-L F1** entre análise gerada e gold.

---

## Logs e auditoria

```bash
# resumo das execuções do dia
jq -c 'select(.event=="end" and .node=="agent")' logs/audit-$(date +%Y%m%d).jsonl

# trace completo de um run específico
jq 'select(.run_id=="<RUN_ID>")' logs/traces-$(date +%Y%m%d).jsonl
```

Cada linha de `audit-*.jsonl` tem: `run_id`, `ts` (UTC ISO-8601), `node`, `event` (`start`/`end`/`error`), `latency_ms`, mais campos específicos (`patient_id`, `retrieved`, `safe`, `flags`...).

---

## Testes

```bash
pytest                          # 20 testes
pytest tests/test_guardrails.py # só guardrails
pytest tests/test_graph_smoke.py -v
```

Os testes isolam DB/logs/chroma por *fixture* (`conftest.py`), não dependem do Ollama (o `test_graph_smoke.py` mocka a LLM e o RAG).

---
