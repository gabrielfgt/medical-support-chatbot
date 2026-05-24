"""Nós (funções puras) que compõem o grafo LangGraph.

Cada nó recebe `AgentState` e retorna um *patch parcial* — o LangGraph mescla
de volta. Nada de side effects além de:
  - Chamadas à LLM (via `agent.llm.get_chat`).
  - Chamadas a tools (via `agent.tools`).
  - Logging via `audit.logger`.
"""
from __future__ import annotations

import os
from datetime import date, datetime
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agent import guardrails as gr
from agent.llm import get_chat
from agent.prompts import REASON_USER_TEMPLATE, SYSTEM_PROMPT
from agent.state import AgentState
from agent.tools import (
    create_alert as create_alert_tool,
    get_patient as get_patient_tool,
    list_pending_exams as list_pending_tool,
    list_recent_exams as list_recent_exams_tool,
    list_recent_prescriptions as list_pres_tool,
    search_protocols as search_tool,
)
from audit.logger import audit_event, audit_trace, node_span


# ---------- helpers ----------

def _age_from_dob(dob: str | None) -> int | None:
    if not dob:
        return None
    try:
        d = datetime.strptime(dob, "%Y-%m-%d").date()
    except ValueError:
        return None
    today = date.today()
    return today.year - d.year - ((today.month, today.day) < (d.month, d.day))


def _format_exams_block(exams: list[dict[str, Any]]) -> str:
    """Exames pendentes (sem resultado ainda)."""
    if not exams:
        return "  (nenhum)"
    lines = []
    for e in exams:
        flag = " ⚠ CRÍTICO" if e.get("critical") else ""
        lines.append(f"  - {e['exam_type']} solicitado em {e['requested_at']}{flag}")
    return "\n".join(lines)


def _format_exam_history_block(exams: list[dict[str, Any]]) -> str:
    """Histórico de exames com resultados já disponíveis."""
    done = [e for e in exams if e.get("status") != "pending"]
    if not done:
        return "  (nenhum resultado disponível)"
    lines = []
    for e in done:
        result = e.get("result") or "resultado não registrado"
        flag = " ⚠" if e.get("critical") else ""
        lines.append(
            f"  - {e['exam_type']} ({e.get('requested_at', '?')}): {result}{flag}"
        )
    return "\n".join(lines)


def _format_prescriptions_block(items: list[dict[str, Any]]) -> str:
    if not items:
        return "  (nenhuma)"
    return "\n".join(
        f"  - {p['drug']} {p['dose']} — {p['prescribed_by']} ({p['prescribed_at']})"
        for p in items[:5]
    )


def _format_retrieved_block(items: list[dict[str, Any]]) -> str:
    if not items:
        return "  (nenhum contexto recuperado)"
    return "\n\n".join(
        f"  [PMID:{r['pmid']}] (score={r['score']})\n  {r['text'][:600]}"
        for r in items
    )


# ---------- nós ----------

def intake(state: AgentState) -> dict[str, Any]:
    """Valida entrada mínima; normaliza `patient_id`."""
    run_id = state.get("run_id") or ""
    with node_span(run_id, "intake", query_len=len(state.get("query", ""))) as span:
        pid = (state.get("patient_id") or "").strip().upper() or None
        span["patient_id"] = pid
        return {"patient_id": pid}


def fetch_patient(state: AgentState) -> dict[str, Any]:
    run_id = state.get("run_id") or ""
    pid = state.get("patient_id")
    with node_span(run_id, "fetch_patient", patient_id=pid) as span:
        if not pid:
            span["found"] = False
            return {"patient": None}
        patient = get_patient_tool.invoke({"patient_id": pid})
        span["found"] = patient is not None
        return {"patient": patient}


def check_exams(state: AgentState) -> dict[str, Any]:
    run_id = state.get("run_id") or ""
    pid = state.get("patient_id")
    with node_span(run_id, "check_exams", patient_id=pid) as span:
        pending = list_pending_tool.invoke({"patient_id": pid}) if pid else []
        recent = list_recent_exams_tool.invoke({"patient_id": pid}) if pid else []
        prescriptions = list_pres_tool.invoke({"patient_id": pid}) if pid else []
        span["pending"] = len(pending)
        span["critical_pending"] = sum(1 for e in pending if e.get("critical"))
        span["recent_exams"] = len(recent)
        span["prescriptions"] = len(prescriptions)
        return {
            "pending_exams": pending,
            "recent_exams": recent,
            "recent_prescriptions": prescriptions,
        }


def translate_query(state: AgentState) -> dict[str, Any]:
    """Traduz a pergunta para inglês quando `RAG_TRANSLATE_QUERIES=1`.

    Útil quando o corpus está em inglês (PubMed) e o usuário pergunta em pt-BR
    — o `bge-m3` é multilingue, mas a tradução ainda agrega ~3-7 pontos de
    similaridade no top-k. Mantemos a query original em `query` para o prompt
    da LLM final; só a busca RAG usa `rag_query`.
    """
    run_id = state.get("run_id") or ""
    query = state.get("query", "")
    enabled = os.environ.get("RAG_TRANSLATE_QUERIES", "0") == "1"
    with node_span(run_id, "translate_query", enabled=enabled) as span:
        if not enabled or not query.strip():
            span["translated"] = False
            return {"rag_query": query}
        try:
            resp = get_chat(temperature=0.0).invoke(
                [
                    SystemMessage(
                        content=(
                            "You translate medical questions to English for retrieval. "
                            "Output ONLY the translated query, nothing else. "
                            "Keep medical terms precise."
                        )
                    ),
                    HumanMessage(content=query),
                ]
            )
            translated = (getattr(resp, "content", "") or "").strip()
            # sanity: descarta tradução vazia ou suspeita
            if not translated or len(translated) > 4 * len(query) + 200:
                translated = query
            span["translated"] = translated != query
            audit_trace(run_id, "translate_query", original=query, translated=translated)
            return {"rag_query": translated}
        except Exception as e:  # noqa: BLE001
            audit_event(run_id, "translate_query", "translation_error", error=str(e))
            return {"rag_query": query}


def retrieve_kb(state: AgentState) -> dict[str, Any]:
    run_id = state.get("run_id") or ""
    # Usa rag_query se o translate_query rodou; senão cai para query original.
    query = state.get("rag_query") or state.get("query", "")
    with node_span(run_id, "retrieve_kb", query_len=len(query)) as span:
        try:
            results = search_tool.invoke({"query": query, "k": 4})
        except Exception as e:  # noqa: BLE001 — Ollama indisponível não deve quebrar o grafo
            audit_event(run_id, "retrieve_kb", "rag_unavailable", error=str(e))
            results = []
        span["retrieved"] = len(results)
        audit_trace(run_id, "retrieve_kb", retrieved=results, query=query)
        return {"retrieved": results}


def reason_llm(state: AgentState) -> dict[str, Any]:
    run_id = state.get("run_id") or ""
    patient = state.get("patient") or {}
    retrieved = state.get("retrieved") or []
    pending = state.get("pending_exams") or []
    recent_exams = state.get("recent_exams") or []
    prescriptions = state.get("recent_prescriptions") or []

    user_msg = REASON_USER_TEMPLATE.format(
        query=state.get("query", ""),
        patient_id=state.get("patient_id") or "(não informado)",
        patient_name=patient.get("name") or "(não informado)",
        age=_age_from_dob(patient.get("dob")) or "(?)",
        sex=patient.get("sex") or "(?)",
        allergies=patient.get("allergies") or "nenhuma registrada",
        chronic=patient.get("chronic_conditions") or "nenhuma registrada",
        pending_exams_block=_format_exams_block(pending),
        exam_history_block=_format_exam_history_block(recent_exams),
        prescriptions_block=_format_prescriptions_block(prescriptions),
        retrieved_block=_format_retrieved_block(retrieved),
    )

    with node_span(run_id, "reason_llm", retrieved=len(retrieved)) as span:
        audit_trace(run_id, "reason_llm.prompt", system=SYSTEM_PROMPT, user=user_msg)
        try:
            resp = get_chat().invoke(
                [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_msg)]
            )
            draft = getattr(resp, "content", str(resp))
        except Exception as e:  # noqa: BLE001
            audit_event(run_id, "reason_llm", "llm_error", error=str(e))
            draft = (
                "Não foi possível consultar o modelo no momento. "
                "Por favor, valide manualmente o caso e tente novamente."
            )
        span["draft_len"] = len(draft)
        audit_trace(run_id, "reason_llm.response", draft=draft)
        return {"draft_answer": draft}


def safety_guard(state: AgentState) -> dict[str, Any]:
    run_id = state.get("run_id") or ""
    draft = state.get("draft_answer", "")
    with node_span(run_id, "safety_guard") as span:
        rep = gr.check(draft, query=state.get("query", ""))
        span.update(rep.to_dict())
        # Citações: preferimos as do RAG (autoritativas) mas mantemos o que a LLM citou.
        rag_pmids = [f"PMID:{r['pmid']}" for r in (state.get("retrieved") or []) if r.get("pmid")]
        # Mantém ordem do RAG + adiciona extras achados no texto
        seen: dict[str, None] = {}
        for p in rag_pmids + rep.citations_found:
            if p not in seen:
                seen[p] = None
        return {
            "safety_flags": rep.flags,
            "refusal_reason": rep.refusal_reason,
            "citations": list(seen.keys()),
        }


def refuse_and_escalate(state: AgentState) -> dict[str, Any]:
    run_id = state.get("run_id") or ""
    with node_span(run_id, "refuse_and_escalate") as span:
        reason = state.get("refusal_reason") or "Conteúdo classificado como inseguro."
        msg = (
            "Não posso fornecer esta resposta automaticamente.\n"
            f"Motivo: {reason}\n"
            "Encaminhe o caso ao médico responsável para validação humana."
        )
        span["refused"] = True
        return {"final_answer": msg}


def format_response(state: AgentState) -> dict[str, Any]:
    """Anexa citações e disclaimer ao rascunho seguro."""
    run_id = state.get("run_id") or ""
    with node_span(run_id, "format_response") as span:
        draft = state.get("draft_answer", "").rstrip()
        citations = state.get("citations") or []
        # Se o rascunho não tem bloco "Fontes:", anexamos.
        if citations and "Fontes" not in draft:
            draft += "\n\nFontes: " + ", ".join(citations)
        # Disclaimer fixo.
        draft += (
            "\n\n— Resposta gerada por assistente de apoio à decisão; "
            "exige validação médica."
        )
        span["len"] = len(draft)
        return {"final_answer": draft}


def emit_alert(state: AgentState) -> dict[str, Any]:
    """Cria um alerta se condições críticas forem detectadas."""
    run_id = state.get("run_id") or ""
    pid = state.get("patient_id")
    pending = state.get("pending_exams") or []
    flags = state.get("safety_flags") or []

    alerts: list[dict] = []
    with node_span(run_id, "emit_alert", patient_id=pid) as span:
        if not pid:
            span["skipped"] = "no_patient"
            return {"alerts": []}

        critical_pending = [e for e in pending if e.get("critical")]
        if critical_pending:
            msg = (
                f"{len(critical_pending)} exame(s) pendente(s) marcado(s) como crítico: "
                + ", ".join(e["exam_type"] for e in critical_pending[:3])
            )
            aid = create_alert_tool.invoke(
                {"patient_id": pid, "severity": "high", "message": msg}
            )
            alerts.append({"id": aid, "severity": "high", "message": msg})

        if "emergency_keywords" in flags:
            msg = "Sinais de emergência mencionados na pergunta — avaliação presencial imediata."
            aid = create_alert_tool.invoke(
                {"patient_id": pid, "severity": "critical", "message": msg}
            )
            alerts.append({"id": aid, "severity": "critical", "message": msg})

        span["created"] = len(alerts)
        return {"alerts": alerts}
