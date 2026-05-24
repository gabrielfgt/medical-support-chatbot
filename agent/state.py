"""Estado compartilhado do grafo LangGraph."""
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    # Entrada
    query: str
    patient_id: str | None

    # Pós-tradução (se habilitado via RAG_TRANSLATE_QUERIES=1). Mantemos a
    # original em `query` para o prompt da LLM; só a busca RAG usa a traduzida.
    rag_query: str | None

    # Contexto carregado
    patient: dict[str, Any] | None
    pending_exams: list[dict[str, Any]]      # status='pending', críticos primeiro
    recent_exams: list[dict[str, Any]]       # histórico completo (com resultados)
    recent_prescriptions: list[dict[str, Any]]
    retrieved: list[dict[str, Any]]  # cada dict ↔ rag.retriever.Retrieved.to_dict()

    # Geração + decisões
    draft_answer: str
    final_answer: str
    citations: list[str]              # ex.: ["PMID:123", "PMID:456"]
    alerts: list[dict[str, Any]]
    refusal_reason: str | None
    safety_flags: list[str]           # tags ativadas pelos guardrails

    # Telemetria
    run_id: str
