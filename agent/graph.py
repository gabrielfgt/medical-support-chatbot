"""Construção e compilação do StateGraph."""
from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from agent import nodes as N
from agent.state import AgentState
from audit.logger import audit_event, new_run_id


def _route_after_safety(state: AgentState) -> str:
    return "refuse" if state.get("refusal_reason") else "format"


def _should_alert(state: AgentState) -> str:
    pending = state.get("pending_exams") or []
    flags = state.get("safety_flags") or []
    if any(e.get("critical") for e in pending) or "emergency_keywords" in flags:
        return "alert"
    return "skip"


def build_graph():
    g: StateGraph = StateGraph(AgentState)

    g.add_node("intake", N.intake)
    g.add_node("fetch_patient", N.fetch_patient)
    g.add_node("check_exams", N.check_exams)
    g.add_node("translate_query", N.translate_query)
    g.add_node("retrieve_kb", N.retrieve_kb)
    g.add_node("reason_llm", N.reason_llm)
    g.add_node("safety_guard", N.safety_guard)
    g.add_node("refuse_and_escalate", N.refuse_and_escalate)
    g.add_node("format_response", N.format_response)
    g.add_node("emit_alert", N.emit_alert)

    g.add_edge(START, "intake")
    g.add_edge("intake", "fetch_patient")
    g.add_edge("fetch_patient", "check_exams")
    g.add_edge("check_exams", "translate_query")
    g.add_edge("translate_query", "retrieve_kb")
    g.add_edge("retrieve_kb", "reason_llm")
    g.add_edge("reason_llm", "safety_guard")

    g.add_conditional_edges(
        "safety_guard",
        _route_after_safety,
        {"refuse": "refuse_and_escalate", "format": "format_response"},
    )

    g.add_conditional_edges(
        "format_response",
        _should_alert,
        {"alert": "emit_alert", "skip": END},
    )
    g.add_edge("emit_alert", END)
    g.add_edge("refuse_and_escalate", END)

    return g.compile()


def run_agent(query: str, patient_id: str | None = None) -> dict[str, Any]:
    """Helper de alto nível: monta o estado, dispara o grafo, retorna dict final."""
    graph = build_graph()
    run_id = new_run_id()
    audit_event(run_id, "agent", "start", patient_id=patient_id, query_len=len(query))
    initial: AgentState = {
        "query": query,
        "patient_id": patient_id,
        "run_id": run_id,
    }
    final = graph.invoke(initial)
    audit_event(
        run_id,
        "agent",
        "end",
        refused=bool(final.get("refusal_reason")),
        alerts=len(final.get("alerts") or []),
        citations=len(final.get("citations") or []),
    )
    final["run_id"] = run_id
    return dict(final)
