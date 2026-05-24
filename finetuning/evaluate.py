"""Avaliação do modelo no split `test`.

Métricas:
  - **Classificação** (`final_decision`): accuracy + macro-F1.
  - **Texto livre** (`LONG_ANSWER` ↔ análise gerada): ROUGE-L F1.

O modelo pode ser servido de 3 jeitos:
  1. Ollama (default) — usa o tag do .env (gemma4:e2b ou gemma4-medical).
  2. mlx-lm (não default) — útil pós-fuse antes de exportar GGUF.
  3. Modo "stub" — só para validar o pipeline sem chamar LLM.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from rouge_score import rouge_scorer
from sklearn.metrics import classification_report

DECISIONS = ["yes", "no", "maybe"]

USER_RE = re.compile(r"<start_of_turn>user\n(.*?)\n<end_of_turn>", re.DOTALL)
MODEL_RE = re.compile(r"<start_of_turn>model\n(.*?)\n<end_of_turn>", re.DOTALL)


def _parse_example(text: str) -> tuple[str, str]:
    """Recupera user prompt e gold answer a partir do chat template serializado."""
    u = USER_RE.search(text)
    m = MODEL_RE.search(text)
    if not u or not m:
        raise ValueError("Exemplo sem user/model turns esperados.")
    return u.group(1).strip(), m.group(1).strip()


def _extract_decision(text: str) -> str:
    """Extrai a decisão final (yes/no/maybe) do texto gerado, com tolerância."""
    lower = text.lower()
    m = re.search(r"decis[aã]o final[:\s]+(yes|no|maybe)", lower)
    if m:
        return m.group(1)
    # fallback: última ocorrência de uma decisão válida
    found = [d for d in DECISIONS if d in lower]
    return found[-1] if found else "maybe"


def _extract_analysis(text: str) -> str:
    """Recupera a parte 'Análise: ...' do texto, antes de 'Decisão final:'."""
    m = re.search(r"an[aá]lise[:\s]+(.*?)(?:decis[aã]o final|$)", text, re.IGNORECASE | re.DOTALL)
    return (m.group(1) if m else text).strip()


def _make_generator(backend: str, model: str):
    """Retorna função generate(prompt) -> str."""
    if backend == "stub":
        return lambda p: "Análise: stub.\nDecisão final: maybe"

    if backend == "ollama":
        from langchain_ollama import ChatOllama  # lazy import

        chat = ChatOllama(
            model=model,
            temperature=0.0,
            num_ctx=4096,
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        )

        def gen(prompt: str) -> str:
            resp = chat.invoke(
                [
                    ("system", "Você é um assistente clínico. Responda no formato 'Análise: ...\\nDecisão final: yes|no|maybe'."),
                    ("user", prompt),
                ]
            )
            return getattr(resp, "content", str(resp))

        return gen

    if backend == "mlx":  # pragma: no cover - só roda em Apple Silicon
        from mlx_lm import generate, load  # type: ignore

        m, tok = load(model)

        def gen(prompt: str) -> str:
            full = (
                "<start_of_turn>user\n"
                + prompt
                + "\n<end_of_turn>\n<start_of_turn>model\n"
            )
            return generate(m, tok, prompt=full, max_tokens=512, verbose=False)

        return gen

    raise ValueError(f"backend desconhecido: {backend}")


def evaluate(
    test_path: Path,
    backend: str,
    model: str,
    limit: int | None,
    out_path: Path,
) -> dict:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    gen = _make_generator(backend, model)

    y_true: list[str] = []
    y_pred: list[str] = []
    rouge_f1_sum = 0.0
    n = 0

    samples = []
    with test_path.open(encoding="utf-8") as f:
        for line in f:
            if limit is not None and n >= limit:
                break
            row = json.loads(line)
            user_prompt, gold_full = _parse_example(row["text"])
            gold_decision = _extract_decision(gold_full)
            gold_analysis = _extract_analysis(gold_full)

            pred_full = gen(user_prompt)
            pred_decision = _extract_decision(pred_full)
            pred_analysis = _extract_analysis(pred_full)

            r = scorer.score(gold_analysis, pred_analysis)["rougeL"].fmeasure
            rouge_f1_sum += r
            y_true.append(gold_decision)
            y_pred.append(pred_decision)
            n += 1
            samples.append(
                {
                    "pmid": row.get("pmid"),
                    "gold_decision": gold_decision,
                    "pred_decision": pred_decision,
                    "rougeL_f1": round(r, 4),
                }
            )

    report = classification_report(
        y_true, y_pred, labels=DECISIONS, zero_division=0, output_dict=True
    )
    summary = {
        "backend": backend,
        "model": model,
        "n_samples": n,
        "rougeL_f1_mean": round(rouge_f1_sum / max(n, 1), 4),
        "classification": report,
        "samples_head": samples[:10],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--test", default="dataset/processed/test.jsonl")
    p.add_argument("--backend", choices=["ollama", "mlx", "stub"], default="ollama")
    p.add_argument(
        "--model",
        default=os.environ.get("OLLAMA_MODEL", "gemma4:e2b"),
        help="Tag Ollama, path MLX, ou 'stub'.",
    )
    p.add_argument("--limit", type=int, default=None, help="Avalia só N amostras (debug).")
    p.add_argument("--out", default="eval_report.json")
    args = p.parse_args()

    s = evaluate(Path(args.test), args.backend, args.model, args.limit, Path(args.out))
    # imprime sumário compacto
    print(
        json.dumps(
            {
                "n": s["n_samples"],
                "rougeL_f1_mean": s["rougeL_f1_mean"],
                "accuracy": s["classification"]["accuracy"],
                "macro_f1": s["classification"]["macro avg"]["f1-score"],
                "out": str(args.out),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
