"""Testa a etapa offline da pipeline de FT: formatação + split estratificado."""
from __future__ import annotations

import json
import re
from pathlib import Path

from finetuning import prepare_data as pd


def test_anonymize_masks_pii():
    raw = "contato dr@ex.com tel (11) 91234-5678 cpf 12345678901"
    out = pd.anonymize(raw)
    assert "[EMAIL]" in out
    assert "[PHONE]" in out
    assert "[ID]" in out


def test_format_example_uses_gemma_template():
    s = pd._format_example(
        "Vacina X reduz Y?",
        ["Contexto A.", "Contexto B."],
        "Análise extensa.",
        "yes",
    )
    assert "<start_of_turn>user" in s
    assert "<start_of_turn>model" in s
    assert s.count("<end_of_turn>") == 2
    assert "Decisão final: yes" in s


def test_stratified_split_preserves_distribution():
    rows = [
        {"pmid": str(i), "question": "q", "contexts": ["c"], "long_answer": "la", "final_decision": "yes"}
        for i in range(100)
    ] + [
        {"pmid": str(100 + i), "question": "q", "contexts": ["c"], "long_answer": "la", "final_decision": "no"}
        for i in range(80)
    ] + [
        {"pmid": str(200 + i), "question": "q", "contexts": ["c"], "long_answer": "la", "final_decision": "maybe"}
        for i in range(60)
    ]
    train, valid, test = pd._stratified_split(rows)
    total = len(train) + len(valid) + len(test)
    assert total == len(rows)
    # ~80/10/10
    assert 0.75 < len(train) / total < 0.85
    # cada split tem as 3 classes
    for split in (train, valid, test):
        labels = {r["final_decision"] for r in split}
        assert labels == {"yes", "no", "maybe"}


def test_write_jsonl_roundtrip(tmp_path: Path):
    rows = [
        {"pmid": "1", "question": "Q?", "contexts": ["abc context."], "long_answer": "A.", "final_decision": "yes"},
        {"pmid": "2", "question": "Q2?", "contexts": ["def context."], "long_answer": "B.", "final_decision": "no"},
    ]
    out = tmp_path / "train.jsonl"
    n = pd._write_jsonl(rows, out)
    assert n == 2
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        obj = json.loads(line)
        assert "text" in obj and "pmid" in obj
        assert re.search(r"Decisão final: (yes|no)", obj["text"])
