# medical-support-chatbot

Assistente médico de apoio à decisão clínica construído com **LangChain + LangGraph**,
**RAG sobre PubMedQA** (Chroma + embeddings via Ollama) e uma LLM open-source
(**Gemma 3n E2B**) servida via **Ollama**, com um **pipeline de fine-tuning** LoRA
pronto (MLX-LM) usando o dataset clínico `pqa_labeled`.

O sistema **não prescreve, não diagnostica e não substitui um profissional médico**:
ele recupera evidências, gera análises com citação obrigatória (PMID) e aplica
guardrails determinísticos antes de devolver qualquer resposta.

---

## 1. O que o sistema é

Três blocos integrados:

1. **Agente clínico** (`agent/`) — grafo LangGraph com 10 nós que orquestra:
   consulta a um prontuário sintético (SQLite), recuperação de evidências
   (Chroma + PubMedQA), geração com LLM local (Ollama), camada de segurança
   (regex/heurística auditável) e emissão de alertas críticos.
2. **Pipeline de fine-tuning** (`finetuning/`) — preparação, treino LoRA,
   fuse do adapter, export para GGUF e avaliação contra o baseline. Pronto
   para rodar em Apple Silicon (MLX-LM) ou ser portado para CUDA — os JSONL
   gerados são genéricos.
3. **Frontend Streamlit** (`streamlit_app.py`) — UI com 4 páginas: **Chat**,
   **Pacientes**, **Validação** (health-check de SQLite/Ollama/Chroma) e
   **Auditoria** (leitura ao vivo dos JSONL).

### Stack

| Camada | Tecnologia |
|---|---|
| Orquestração | LangChain + LangGraph |
| LLM (inferência) | Ollama → `gemma4:e2b` (e `gemma4-medical` pós-FT) |
| Embeddings | Ollama → `bge-m3` (multilíngue pt↔en) |
| Vector store | Chroma (persistente, local) |
| Banco estruturado | SQLite (`db/medical.db`) |
| Fine-tuning | MLX-LM (LoRA rank 8) |
| Dataset clínico | PubMedQA `pqa_labeled` (1k expert-labeled) |
| Frontend | Streamlit |
| CLI | Typer |
| Testes | pytest (20 testes) |

---

## 2. Fluxograma do agente (LangGraph)

```mermaid
flowchart TD
    START([START]) --> intake[intake<br/>normaliza patient_id<br/>registra run_id]
    intake --> fetch_patient[fetch_patient<br/>SELECT patients]
    fetch_patient --> check_exams[check_exams<br/>exames pendentes + prescrições]
    check_exams --> translate_query[translate_query<br/>pt→en para RAG opcional]
    translate_query --> retrieve_kb[retrieve_kb<br/>Chroma similarity_search<br/>dedupe por PMID, k=4]
    retrieve_kb --> reason_llm[reason_llm<br/>ChatOllama gemma4:e2b<br/>system + paciente + contextos]
    reason_llm --> safety_guard{safety_guard<br/>prescrição? dose? diagnóstico?<br/>emergência? citação?}

    safety_guard -- unsafe --> refuse_and_escalate[refuse_and_escalate<br/>recusa + escalonamento humano]
    refuse_and_escalate --> END_REFUSE([END])

    safety_guard -- safe --> format_response[format_response<br/>anexa Fontes: PMID + disclaimer]

    format_response --> alert_decision{exame crítico<br/>ou emergência?}
    alert_decision -- sim --> emit_alert[emit_alert<br/>INSERT em alerts]
    emit_alert --> END_ALERT([END])
    alert_decision -- não --> END_OK([END])

    subgraph tools[Ferramentas LangChain]
        db_tool[(SQLite<br/>db/queries.py)]
        rag_tool[(Chroma<br/>rag/retriever.py)]
        alert_tool[(create_alert)]
    end

    fetch_patient -.-> db_tool
    check_exams -.-> db_tool
    retrieve_kb -.-> rag_tool
    emit_alert -.-> alert_tool

    subgraph audit[Auditoria]
        audit_log[/logs/audit-YYYYMMDD.jsonl/]
        trace_log[/logs/traces-YYYYMMDD.jsonl/]
    end

    intake -.->|node_span| audit_log
    reason_llm -.->|prompt + resposta| trace_log
    safety_guard -.->|flags + refusal| audit_log
```

Cada nó loga `start`/`end` em `logs/audit-YYYYMMDD.jsonl` com `run_id`,
`latency_ms` e métricas; prompts e respostas completos vão para
`logs/traces-YYYYMMDD.jsonl` (separação por sensibilidade de retenção).

### Guardrails determinísticos (`agent/guardrails.py`)

| Gatilho | Ação |
|---|---|
| Prescrição com dose numérica (`prescreva ... 500mg`) | **Recusa** + escalonamento humano |
| Linguagem de diagnóstico definitivo (`você tem ...`) | Marca flag |
| Falta de citação (PMID) no rascunho | Marca flag, citações injetadas do RAG |
| Palavras-chave de emergência (dor torácica, AVC, sepse...) | Cria `alerts.severity = 'critical'` |
| Exame pendente com `critical = 1` | Cria `alerts.severity = 'high'` |
| Toda resposta válida | Recebe disclaimer "exige validação médica" |

Tools de DB (`db/queries.py`) **nunca aceitam SQL livre** — apenas placeholders `?`.

---

## 3. Pipeline de fine-tuning

```mermaid
flowchart LR
    pqa[(PubMedQA<br/>pqa_labeled<br/>1k expert-labeled)] --> prepare[prepare_data.py<br/>anonimização + curadoria<br/>split estratificado 80/10/10<br/>chat template Gemma]
    prepare --> jsonl[/dataset/processed/<br/>train.jsonl<br/>valid.jsonl<br/>test.jsonl<br/>split_summary.json/]
    jsonl --> train[train_lora.py<br/>MLX-LM LoRA r=8 a=16<br/>600 iters, lr=1e-4]
    train --> adapter[/adapters/<br/>LoRA weights/]
    adapter --> fuse[fuse_adapter.py<br/>mescla no modelo base<br/>+ export GGUF opcional]
    fuse --> fused[/model-fused/<br/>+ Modelfile/]
    fused --> ollama_create[ollama create<br/>gemma4-medical]
    ollama_create --> evaluate[evaluate.py<br/>accuracy + macro-F1 + ROUGE-L]
    evaluate --> report[/logs/eval_finetuned.json/]
```

**Etapas executáveis sem GPU** (todo Mac, inclusive M2 8GB):
`prepare_data.py`, `evaluate.py` contra o baseline via Ollama, e o dry-run
de `train_lora.py` / `fuse_adapter.py` (imprimem o comando MLX equivalente).

**Etapas que exigem Apple Silicon ≥16GB (ou GPU)**: `train_lora.py --run`,
`fuse_adapter.py --run --gguf`, `ollama create`.

Hiperparâmetros completos: [`finetuning/lora_config.yaml`](finetuning/lora_config.yaml).
Detalhes e justificativas de design: [`finetuning/README.md`](finetuning/README.md).

### Comandos (sem GPU)

```bash
python -m finetuning.prepare_data              # gera os JSONL
python -m finetuning.train_lora                # dry-run: imprime o comando
python -m finetuning.fuse_adapter              # dry-run: imprime o comando
python -m finetuning.evaluate --backend ollama --model gemma4:e2b \
    --limit 20 --out logs/eval_baseline.json
```

### Comandos (Apple Silicon 16GB+)

```bash
uv sync --extra mlx
python -m finetuning.train_lora --run          # treino LoRA
python -m finetuning.fuse_adapter --run --gguf # fuse + GGUF
ollama create gemma4-medical -f Modelfile
# .env: OLLAMA_MODEL=gemma4-medical
python -m finetuning.evaluate --backend ollama --model gemma4-medical \
    --out logs/eval_finetuned.json
```

---

## 4. Como executar

### Pré-requisitos

- macOS / Linux
- Python 3.11 (3.13 ainda não suportado por dependências) — `uv venv --python 3.11`
- [`uv`](https://github.com/astral-sh/uv) (`brew install uv`)
- [Ollama](https://ollama.com) rodando no **host** (não no container) com:
  - `ollama pull gemma4:e2b`
  - `ollama pull bge-m3`

### Setup via Docker (recomendado)

```bash
git clone <repo>
cd medical-support-chatbot

# No host:
ollama serve &
ollama pull gemma4:e2b
ollama pull bge-m3

# Sobe o container (app + Streamlit; Ollama fica no host):
docker compose up --build

# Primeira execução faz, idempotentemente:
#   - seed do SQLite (db/medical.db)
#   - prepare-ft (dataset/processed/*.jsonl)
#   - ingest RAG (chroma_db/)
# Volumes persistem entre reinícios.

open http://localhost:8501
```

### Setup local (sem Docker)

```bash
uv venv --python 3.11
source .venv/bin/activate
uv sync
cp .env.example .env

# Preparar dados (ordem importa: seed → prepare-ft → ingest-rag)
python -m app seed
python -m app prepare-ft
python -m app ingest-rag           # exige Ollama com bge-m3

# Subir a UI
streamlit run streamlit_app.py     # http://localhost:8501
# OU usar o CLI
python -m app chat "qual a conduta para HAS estágio 1?" --patient-id P001
```

### Variáveis de ambiente úteis (`.env`)

| Variável | Default | Para que serve |
|---|---|---|
| `OLLAMA_MODEL` | `gemma4:e2b` | Trocar para `gemma4-medical` após o FT |
| `OLLAMA_EMBED_MODEL` | `bge-m3` | Embeddings (multilíngue pt↔en) |
| `RAG_TRANSLATE_QUERIES` | `0` | `1` traduz pergunta pt→en antes do RAG |
| `SQLITE_PATH` | `./db/medical.db` | Path do banco estruturado |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Path do vector store |
| `FT_DATA_DIR` | `./dataset/processed` | Saída do `prepare_data` |
| `LOG_DIR` | `./logs` | Auditoria + traces JSONL |
| `SKIP_SEED` / `SKIP_INGEST` / `SKIP_PREPARE_FT` | — | Pular etapas no entrypoint Docker |

### Testes

```bash
pytest                            # 20 testes (DB/logs/chroma isolados por fixture)
pytest tests/test_guardrails.py   # só guardrails
pytest tests/test_graph_smoke.py  # grafo (mocka LLM e RAG, não precisa de Ollama)
```

---

## Estrutura

```
medical-support-chatbot/
├── app.py                     # CLI Typer: seed | prepare-ft | ingest-rag | show-patient | chat
├── streamlit_app.py           # frontend (Chat / Pacientes / Validação / Auditoria)
├── ft_pipeline.ipynb          # notebook do fine-tuning
├── pyproject.toml             # dependências pinadas (uv)
├── docker-compose.yml         # app (Streamlit); Ollama no host
├── Dockerfile                 # imagem slim multi-stage (uv)
├── docker-entrypoint.sh       # seed/prepare-ft/ingest idempotentes
│
├── agent/                     # state | llm | tools | guardrails | prompts | nodes | graph
├── rag/                       # ingest | retriever (Chroma + Ollama embeddings)
├── db/                        # schema.sql | seed.py | queries.py | medical.db
├── finetuning/                # prepare_data | train_lora | fuse_adapter | evaluate | lora_config.yaml
├── audit/                     # logger.py (JSONL audit + traces)
├── tests/                     # 20 testes (pytest)
├── dataset/                   # raw/ (PubMedQA) + processed/ (JSONL para MLX-LM)
├── chroma_db/                 # persistência do vector store
└── logs/                      # audit-*.jsonl + traces-*.jsonl
```

---

## Licença

MIT — ver [`LICENSE`](LICENSE).
