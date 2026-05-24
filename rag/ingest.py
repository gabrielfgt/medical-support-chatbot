"""Indexa os contextos do PubMedQA num Chroma persistente.

Cada *contexto* (abstract/snippet) vira um Document; metadados levam o PMID, a
pergunta de origem e a decisão final, para citação posterior pelo agente.

Embeddings: Ollama `nomic-embed-text` (default — leve, multilingual o suficiente).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings


def _load_rows() -> Iterable[dict]:
    """Tenta HuggingFace primeiro, depois arquivo bruto local."""
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
        for r in ds:
            ctxs = r.get("context", {})
            contexts = ctxs.get("contexts", []) if isinstance(ctxs, dict) else []
            yield {
                "pmid": str(r.get("pubid", "")),
                "question": r.get("question", ""),
                "contexts": contexts,
                "final_decision": str(r.get("final_decision", "")).lower(),
            }
        return
    except Exception as e:
        print(f"[ingest] HuggingFace falhou ({e}); tentando dataset/raw/ori_pqal.json")

    raw = Path("dataset/raw/ori_pqal.json")
    if not raw.exists():
        raise SystemExit(
            "Sem rede e sem dataset/raw/ori_pqal.json. Baixe de "
            "https://github.com/pubmedqa/pubmedqa (data/ori_pqal.json)."
        )
    data = json.loads(raw.read_text(encoding="utf-8"))
    for pmid, r in data.items():
        yield {
            "pmid": str(pmid),
            "question": r.get("QUESTION", ""),
            "contexts": r.get("CONTEXTS", []),
            "final_decision": str(r.get("final_decision", "")).lower(),
        }


def build_documents(rows: Iterable[dict]) -> list[Document]:
    docs: list[Document] = []
    for r in rows:
        for i, ctx in enumerate(r["contexts"]):
            ctx = (ctx or "").strip()
            if len(ctx) < 30:
                continue
            docs.append(
                Document(
                    page_content=ctx,
                    metadata={
                        "pmid": r["pmid"],
                        "chunk": i,
                        "question": r["question"][:240],
                        "final_decision": r["final_decision"],
                        "source": f"PMID:{r['pmid']}",
                    },
                )
            )
    return docs


def ingest(persist_dir: str | None = None, collection: str | None = None) -> dict:
    persist_dir = persist_dir or os.environ.get("CHROMA_PERSIST_DIR", "./chroma_db")
    collection = collection or os.environ.get("CHROMA_COLLECTION", "pubmedqa_contexts")
    embed_model = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    embeddings = OllamaEmbeddings(model=embed_model, base_url=base_url)

    docs = build_documents(_load_rows())
    if not docs:
        raise SystemExit("Nenhum documento gerado — verifique a fonte do PubMedQA.")

    # IDs determinísticos para permitir re-execução idempotente.
    ids = [f"{d.metadata['pmid']}::{d.metadata['chunk']}" for d in docs]

    vs = Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
    # Em lotes para evitar timeout de embedding.
    BATCH = 64
    n = 0
    for i in range(0, len(docs), BATCH):
        chunk = docs[i : i + BATCH]
        ids_chunk = ids[i : i + BATCH]
        vs.add_documents(chunk, ids=ids_chunk)
        n += len(chunk)
        print(f"  ingerido {n}/{len(docs)}")

    return {"documents": n, "persist_dir": persist_dir, "collection": collection}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--persist-dir", default=None)
    p.add_argument("--collection", default=None)
    args = p.parse_args()
    summary = ingest(args.persist_dir, args.collection)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
