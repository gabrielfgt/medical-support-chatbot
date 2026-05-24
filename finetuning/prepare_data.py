"""Preparação de dados PubMedQA para fine-tuning supervisionado (Gemma chat template).

Executável localmente — só I/O e regex, sem GPU/Apple Silicon.

Pipeline:
  1. Download/load do `pqa_labeled` (1k expert-labeled) via `datasets`.
  2. Anonimização defensiva (regex de e-mails, telefones, identificadores longos).
  3. Curadoria: descarta amostras com `final_decision` fora de {yes,no,maybe} ou
     `LONG_ANSWER` vazio.
  4. Split estratificado 80/10/10 por `final_decision`.
  5. Formatação no chat template do Gemma e serialização em JSONL no formato
     MLX-LM (`{"text": "..."}` por linha).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

VALID_DECISIONS = {"yes", "no", "maybe"}

# Anonimização: PubMedQA é público e já anônimo, mas o enunciado pede a etapa
# explicitamente. Regex propositalmente conservadoras (não desconfigurar
# números que são parte legítima do dado clínico, como dosagens "5 mg").
EMAIL_RE = re.compile(r"[\w\.\-+]+@[\w\.\-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s\-])?(?:\(\d{2,3}\)\s?)?\d{4,5}[\s\-]?\d{4}")
LONG_ID_RE = re.compile(r"\b\d{9,}\b")  # 9+ dígitos contínuos


def anonymize(text: str) -> str:
    # Ordem importa: identificadores longos contínuos primeiro (senão o regex
    # de telefone consome os primeiros 10 dígitos de um CPF/RG e o ID some).
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = LONG_ID_RE.sub("[ID]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return text


def _format_example(question: str, contexts: list[str], long_answer: str, decision: str) -> str:
    """Aplica o chat template do Gemma (sem BOS — mlx-lm adiciona)."""
    ctx_block = "\n".join(f"- {anonymize(c).strip()}" for c in contexts if c.strip())
    user = (
        "Pergunta clínica: "
        + anonymize(question.strip())
        + ("\nContextos:\n" + ctx_block if ctx_block else "")
    )
    model = (
        "Análise: "
        + anonymize(long_answer.strip())
        + f"\nDecisão final: {decision}"
    )
    return (
        "<start_of_turn>user\n"
        + user
        + "\n<end_of_turn>\n<start_of_turn>model\n"
        + model
        + "\n<end_of_turn>"
    )


def _load_pqal() -> list[dict]:
    """Tenta `datasets.load_dataset`; se falhar (offline), tenta arquivo bruto local."""
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
        rows: list[dict] = []
        for r in ds:
            ctxs = r.get("context", {})
            contexts = ctxs.get("contexts", []) if isinstance(ctxs, dict) else []
            rows.append(
                {
                    "pmid": str(r.get("pubid", "")),
                    "question": r.get("question", ""),
                    "contexts": contexts,
                    "long_answer": r.get("long_answer", ""),
                    "final_decision": str(r.get("final_decision", "")).lower(),
                }
            )
        return rows
    except Exception as e:
        print(f"[prepare_data] HuggingFace falhou ({e}); tentando dataset/raw/ori_pqal.json")
        raw_path = Path("dataset/raw/ori_pqal.json")
        if not raw_path.exists():
            raise SystemExit(
                "Sem rede e sem dataset/raw/ori_pqal.json. Baixe manualmente de "
                "https://github.com/pubmedqa/pubmedqa (data/ori_pqal.json) e tente de novo."
            )
        with raw_path.open(encoding="utf-8") as f:
            raw = json.load(f)
        rows = []
        for pmid, r in raw.items():
            rows.append(
                {
                    "pmid": str(pmid),
                    "question": r.get("QUESTION", ""),
                    "contexts": r.get("CONTEXTS", []),
                    "long_answer": r.get("LONG_ANSWER", ""),
                    "final_decision": str(r.get("final_decision", "")).lower(),
                }
            )
        return rows


def _curate(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if r["final_decision"] not in VALID_DECISIONS:
            continue
        if not r["long_answer"].strip():
            continue
        if not r["question"].strip():
            continue
        out.append(r)
    return out


def _stratified_split(rows: list[dict], ratios=(0.8, 0.1, 0.1), seed: int = 42):
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_label[r["final_decision"]].append(r)
    rng = random.Random(seed)
    train, valid, test = [], [], []
    for label, group in by_label.items():
        rng.shuffle(group)
        n = len(group)
        n_train = int(n * ratios[0])
        n_valid = int(n * ratios[1])
        train += group[:n_train]
        valid += group[n_train : n_train + n_valid]
        test += group[n_train + n_valid :]
    rng.shuffle(train)
    rng.shuffle(valid)
    rng.shuffle(test)
    return train, valid, test


def _write_jsonl(rows: list[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            text = _format_example(
                r["question"], r["contexts"], r["long_answer"], r["final_decision"]
            )
            # Manter também o PMID em metadado fora do `text` (mlx-lm ignora chaves extras).
            f.write(json.dumps({"text": text, "pmid": r["pmid"]}, ensure_ascii=False) + "\n")
            n += 1
    return n


def main(out_dir: str | None = None) -> dict:
    out = Path(out_dir or os.environ.get("FT_DATA_DIR", "./dataset/processed"))
    rows = _load_pqal()
    curated = _curate(rows)
    train, valid, test = _stratified_split(curated)

    counts = {
        "train": _write_jsonl(train, out / "train.jsonl"),
        "valid": _write_jsonl(valid, out / "valid.jsonl"),
        "test": _write_jsonl(test, out / "test.jsonl"),
        "total_raw": len(rows),
        "total_curated": len(curated),
    }
    # Resumo de distribuição (sanidade do split estratificado).
    dist = {
        "train": {d: sum(1 for r in train if r["final_decision"] == d) for d in VALID_DECISIONS},
        "valid": {d: sum(1 for r in valid if r["final_decision"] == d) for d in VALID_DECISIONS},
        "test": {d: sum(1 for r in test if r["final_decision"] == d) for d in VALID_DECISIONS},
    }
    (out / "split_summary.json").write_text(
        json.dumps({"counts": counts, "distribution": dist}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None, help="Diretório de saída (default: dataset/processed)")
    args = p.parse_args()
    summary = main(args.out)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
