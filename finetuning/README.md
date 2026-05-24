# Pipeline de Fine-tuning (MLX-LM)

Esta pasta contém **toda a pipeline de FT pronta**, porém **sem executar o treino**
no MacBook M2 8GB (sem GPU). Os comandos `train_lora.py` e `fuse_adapter.py`
imprimem o comando MLX equivalente em **dry-run por padrão**; basta passar
`--run` em um host com Apple Silicon (16GB+) ou rodar manualmente em outra
infraestrutura (Colab, RunPod) usando os mesmos JSONL gerados.

## Fluxo

```
prepare_data.py  ──►  dataset/processed/{train,valid,test}.jsonl
                        │
                        ▼
train_lora.py    ──►  adapters/                (LoRA adapter weights)
                        │
                        ▼
fuse_adapter.py  ──►  model-fused/             (modelo mesclado)
                        └──►  GGUF opcional    (uso no Ollama)
                        │
                        ▼
evaluate.py      ──►  eval_report.json
```

## Quickstart local (apenas as etapas sem GPU)

```bash
# 1. Geração dos JSONL — leve, roda no Mac M2 sem problema.
python -m finetuning.prepare_data
# verifica: dataset/processed/{train,valid,test}.jsonl + split_summary.json

# 2. Inspeção do comando de treino (dry-run).
python -m finetuning.train_lora            # imprime o comando MLX-LM
python -m finetuning.fuse_adapter          # imprime o comando de fuse + Modelfile Ollama

# 3. Avaliação baseline contra o modelo base via Ollama (sem precisar treinar).
python -m finetuning.evaluate --backend ollama --model gemma4:e2b --limit 20 --out logs/eval_baseline.json
```

## Execução real (host com Apple Silicon, 16GB+ RAM)

```bash
# 1. Instalar extras MLX
uv sync --extra mlx

# 2. Treino LoRA
python -m finetuning.train_lora --run

# 3. Mesclar adapter no modelo base e exportar GGUF
python -m finetuning.fuse_adapter --run --gguf

# 4. Importar no Ollama
ollama create gemma4-medical -f Modelfile

# 5. Re-avaliar
python -m finetuning.evaluate --backend ollama --model gemma4-medical --out logs/eval_finetuned.json
```

## Hiperparâmetros

Ver `lora_config.yaml`. Resumo:

| Item | Valor | Notas |
|---|---|---|
| Modelo base | `mlx-community/gemma-3n-E2B-it-4bit` | Mesmo peso do `gemma4:e2b` no Ollama. |
| LoRA rank / alpha | 8 / 16 | Padrão equilibrado. |
| Camadas LoRA | últimas 8 | Reduz memória; suficiente para domínio. |
| Iterações | 600 | ~12k tokens efetivos com batch=1, seq=2048. |
| LR | 1e-4 | AdamW com `--grad-checkpoint`. |
| Seed | 42 | Reproduzibilidade. |

## Decisões de design

- **Por que pqa_labeled e não pqa_artificial?** O usuário escolheu (8GB de RAM
  + pipeline didática, não busca SOTA). 1k expert-labeled é o suficiente para
  exibir o ciclo completo com qualidade auditável.
- **Por que MLX e não Unsloth/TRL?** Apple Silicon nativo. A pipeline ainda é
  *portável*: `prepare_data.py` cospe JSONL `{"text": ...}` que serve para
  qualquer framework — basta trocar `train_lora.py` por um equivalente CUDA.
- **Por que chat template manual em `prepare_data.py` em vez do tokenizer
  oficial?** O MLX-LM espera JSONL com a string já no template; aplicar aqui
  deixa o dado *inspecionável* (basta abrir o JSONL) e desacopla do tokenizer.
