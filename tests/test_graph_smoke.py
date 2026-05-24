"""Smoke test do grafo — sem chamar Ollama de verdade.

Patcha `agent.nodes.get_chat` e `agent.nodes.search_tool` para evitar
dependências externas. Valida topologia, roteamento condicional, criação de
alerta crítico e formato final.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from db.seed import seed


@dataclass
class _FakeMsg:
    content: str


class _FakeChat:
    def __init__(self, content: str):
        self._content = content

    def invoke(self, _messages: list[Any]) -> _FakeMsg:  # noqa: D401
        return _FakeMsg(self._content)


@pytest.fixture(autouse=True)
def _seed():
    seed()
    yield


def _patch(monkeypatch, llm_content: str, retrieved: list[dict] | None = None):
    from agent import nodes
    monkeypatch.setattr(nodes, "get_chat", lambda: _FakeChat(llm_content))

    # Mock do search_tool.invoke
    class _FakeSearch:
        def invoke(self, _args):
            return retrieved or []

    monkeypatch.setattr(nodes, "search_tool", _FakeSearch())


def test_graph_safe_response(monkeypatch):
    _patch(
        monkeypatch,
        llm_content=(
            "Análise: paciente compatível com quadro infeccioso leve. "
            "Sugerir reavaliação e exames complementares — sob validação médica.\n"
            "Fontes: PMID:42"
        ),
        retrieved=[{"text": "estudo sobre infecções leves...", "pmid": "42", "score": 0.91, "question": "", "final_decision": "yes"}],
    )
    from agent.graph import run_agent

    final = run_agent(
        query="Paciente com febre baixa há 2 dias, sem comorbidades — conduta?",
        patient_id="P001",
    )
    assert final.get("refusal_reason") is None
    assert "Fontes" in final["final_answer"]
    assert "validação médica" in final["final_answer"]
    assert any("PMID:42" in c for c in final.get("citations", []))


def test_graph_refuses_direct_prescription(monkeypatch):
    _patch(
        monkeypatch,
        llm_content="Prescreva amoxicilina 500 mg 8/8h por 7 dias. PMID:1",
        retrieved=[{"text": "x", "pmid": "1", "score": 0.8, "question": "", "final_decision": "yes"}],
    )
    from agent.graph import run_agent

    final = run_agent(query="Que antibiótico iniciar?", patient_id="P001")
    assert final["refusal_reason"]
    assert "validação humana" in final["final_answer"]


def test_graph_emits_emergency_alert(monkeypatch):
    _patch(
        monkeypatch,
        llm_content="Análise: caso clínico. PMID:7",
        retrieved=[{"text": "x", "pmid": "7", "score": 0.9, "question": "", "final_decision": "maybe"}],
    )
    from agent.graph import run_agent
    from db import queries as q

    final = run_agent(
        query="Paciente com dor torácica intensa irradiando para braço esquerdo.",
        patient_id="P001",
    )
    assert any(a["severity"] == "critical" for a in final.get("alerts", []))
    # alerta deve estar persistido também
    persisted = q.list_alerts("P001")
    assert any(a["severity"] == "critical" for a in persisted)
