"""Testes do retriever — focados em dedupe e queries vazias.

Não exigem Ollama: mockamos o Chroma para devolver resultados controlados.
"""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from rag import retriever as r


@dataclass
class _Doc:
    page_content: str
    metadata: dict


class _FakeVS:
    def __init__(self, results):
        self._results = results

    def similarity_search_with_score(self, query, k):
        return self._results[:k]


def _doc(pmid: str, chunk: int, text: str = "x") -> _Doc:
    return _Doc(
        page_content=text,
        metadata={
            "pmid": pmid,
            "chunk": chunk,
            "question": "q",
            "final_decision": "yes",
        },
    )


def test_search_empty_query_returns_empty(monkeypatch):
    monkeypatch.setattr(r, "get_vectorstore", lambda: _FakeVS([]))
    assert r.search("") == []
    assert r.search("   ") == []


def test_search_dedupes_by_pmid_keeping_highest_score(monkeypatch):
    # Simula 3 chunks do PMID 111 (com scores diferentes) e 2 chunks do 222.
    # Chroma devolve distância (menor = melhor). _to_similarity converte.
    fake = [
        (_doc("111", 0), 0.5),  # sim ≈ 0.75
        (_doc("111", 1), 0.8),  # sim ≈ 0.60  (mesmo PMID, pior score)
        (_doc("222", 0), 0.6),  # sim ≈ 0.70
        (_doc("111", 2), 0.4),  # sim ≈ 0.80  (melhor chunk do 111)
        (_doc("333", 0), 0.7),  # sim ≈ 0.65
    ]
    monkeypatch.setattr(r, "get_vectorstore", lambda: _FakeVS(fake))
    results = r.search("query", k=4, overfetch=10)
    pmids = [x.pmid for x in results]
    # 3 papers únicos no top-4 (não existe um 4o paper na fake)
    assert pmids == ["111", "222", "333"]
    # E para o PMID 111, ficou o chunk com a melhor similaridade.
    assert results[0].pmid == "111"
    assert results[0].score == pytest.approx(1.0 - 0.4 / 2.0)


def test_search_without_dedupe_preserves_duplicates(monkeypatch):
    fake = [
        (_doc("111", 0), 0.5),
        (_doc("111", 1), 0.6),
        (_doc("222", 0), 0.7),
    ]
    monkeypatch.setattr(r, "get_vectorstore", lambda: _FakeVS(fake))
    results = r.search("q", k=3, dedupe_by_pmid=False)
    assert [x.pmid for x in results] == ["111", "111", "222"]


def test_search_applies_min_score(monkeypatch):
    fake = [
        (_doc("111", 0), 0.5),  # sim 0.75
        (_doc("222", 0), 1.6),  # sim 0.20 (descarta)
    ]
    monkeypatch.setattr(r, "get_vectorstore", lambda: _FakeVS(fake))
    results = r.search("q", k=4, min_score=0.5)
    assert [x.pmid for x in results] == ["111"]
