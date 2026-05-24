"""Wrapper de alto nível sobre o Chroma para o agente.

Expõe `search(query, k)` retornando objetos serializáveis com texto + source
(PMID). O score é convertido para similaridade [0,1] — Chroma devolve
distância (menor = mais próximo).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


@dataclass(frozen=True)
class Retrieved:
    text: str
    pmid: str
    score: float  # similarity in [0,1] (1 = perfect match)
    question: str = ""
    final_decision: str = ""

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "pmid": self.pmid,
            "score": round(self.score, 4),
            "question": self.question,
            "final_decision": self.final_decision,
        }


_vs_cache: Chroma | None = None


def get_vectorstore() -> Chroma:
    global _vs_cache
    if _vs_cache is not None:
        return _vs_cache
    persist_dir = os.environ.get("CHROMA_PERSIST_DIR", "./chroma_db")
    collection = os.environ.get("CHROMA_COLLECTION", "pubmedqa_contexts")
    embed_model = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    _vs_cache = Chroma(
        collection_name=collection,
        embedding_function=OllamaEmbeddings(model=embed_model, base_url=base_url),
        persist_directory=persist_dir,
    )
    return _vs_cache


def _to_similarity(distance: float) -> float:
    # Chroma usa distância L2/cosine (varia conforme config). Para o default
    # (cosine), distance ∈ [0, 2]; mapeamos para [0,1] de forma monotônica.
    return max(0.0, 1.0 - distance / 2.0)


def search(
    query: str,
    k: int = 4,
    min_score: float = 0.0,
    dedupe_by_pmid: bool = True,
    overfetch: int = 6,
) -> list[Retrieved]:
    """Recupera `k` documentos relevantes do índice.

    Com `dedupe_by_pmid=True` (default), retornamos `k` *papers distintos* —
    se múltiplos chunks do mesmo PMID figuram no top-k bruto, mantemos só o de
    maior score. Para compensar a perda, pedimos `k * overfetch` ao Chroma.
    Em vector stores com paper longo + muitos chunks, isso evita o efeito
    "mesmo paper repetindo nas citações" que polui a explicabilidade.
    """
    if not query or not query.strip():
        return []  # query vazia retorna nada — antes vinha o "top-k default"
    vs = get_vectorstore()
    fetch_k = k * overfetch if dedupe_by_pmid else k
    results = vs.similarity_search_with_score(query, k=fetch_k)
    best_by_pmid: dict[str, Retrieved] = {}
    ordered: list[Retrieved] = []
    for doc, dist in results:
        sim = _to_similarity(float(dist))
        if sim < min_score:
            continue
        md = doc.metadata or {}
        pmid = str(md.get("pmid", ""))
        item = Retrieved(
            text=doc.page_content,
            pmid=pmid,
            score=sim,
            question=str(md.get("question", "")),
            final_decision=str(md.get("final_decision", "")),
        )
        if not dedupe_by_pmid:
            ordered.append(item)
            if len(ordered) >= k:
                break
            continue
        # dedupe: guarda só o melhor chunk por paper
        if pmid not in best_by_pmid or item.score > best_by_pmid[pmid].score:
            best_by_pmid[pmid] = item
    if dedupe_by_pmid:
        ordered = sorted(best_by_pmid.values(), key=lambda r: r.score, reverse=True)[:k]
    return ordered
