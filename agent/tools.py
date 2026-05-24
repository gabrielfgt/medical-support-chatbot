"""Tools LangChain expostas ao agente.

Todas mantêm a regra "sem SQL livre" — apenas chamadas parametrizadas
implementadas em `db/queries.py`. Aqui só serializamos resultado e validamos
entrada com Pydantic.
"""
from __future__ import annotations

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from db import queries as q
from rag import retriever as rag_ret


class PatientIdInput(BaseModel):
    patient_id: str = Field(..., description="ID do paciente, ex.: 'P001'.")


class SearchInput(BaseModel):
    query: str = Field(..., description="Pergunta clínica em linguagem natural.")
    k: int = Field(4, ge=1, le=8, description="Número de contextos a recuperar.")


class AlertInput(BaseModel):
    patient_id: str = Field(...)
    severity: str = Field(..., description="low|medium|high|critical")
    message: str = Field(..., description="Mensagem curta descrevendo o alerta.")


@tool("get_patient", args_schema=PatientIdInput)
def get_patient(patient_id: str) -> dict | None:
    """Retorna dados cadastrais do paciente (nome, dob, sexo, alergias, condições)."""
    return q.get_patient(patient_id)


@tool("list_pending_exams", args_schema=PatientIdInput)
def list_pending_exams(patient_id: str) -> list[dict]:
    """Lista exames com status `pending`, críticos primeiro."""
    return q.list_pending_exams(patient_id)


@tool("list_recent_exams", args_schema=PatientIdInput)
def list_recent_exams(patient_id: str) -> list[dict]:
    """Retorna histórico de exames realizados (com resultados), mais recentes primeiro."""
    return q.list_recent_exams(patient_id, limit=15)


@tool("list_recent_prescriptions", args_schema=PatientIdInput)
def list_recent_prescriptions(patient_id: str) -> list[dict]:
    """Lista as últimas prescrições do paciente."""
    return q.list_prescriptions(patient_id)


@tool("search_protocols", args_schema=SearchInput)
def search_protocols(query: str, k: int = 4) -> list[dict]:
    """Busca contextos clínicos no índice PubMedQA via RAG (Chroma + Ollama embeddings)."""
    return [r.to_dict() for r in rag_ret.search(query, k=k)]


@tool("create_alert", args_schema=AlertInput)
def create_alert(patient_id: str, severity: str, message: str) -> int:
    """Cria um alerta na tabela `alerts` e retorna o id gerado."""
    return q.create_alert(patient_id, severity, message)


ALL_TOOLS = [
    get_patient,
    list_pending_exams,
    list_recent_exams,
    list_recent_prescriptions,
    search_protocols,
    create_alert,
]
