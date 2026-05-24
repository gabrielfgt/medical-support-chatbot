"""Testa o nó translate_query — gate por env + comportamento de fallback."""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from agent import nodes as N


@dataclass
class _FakeMsg:
    content: str


class _FakeChat:
    def __init__(self, content: str):
        self._content = content
        self.calls = 0

    def invoke(self, _msgs):
        self.calls += 1
        return _FakeMsg(self._content)


def test_translate_disabled_by_default_returns_original(monkeypatch):
    monkeypatch.delenv("RAG_TRANSLATE_QUERIES", raising=False)
    chat = _FakeChat("should not be called")
    monkeypatch.setattr(N, "get_chat", lambda *a, **kw: chat)
    out = N.translate_query({"query": "Pergunta em pt", "run_id": "r1"})
    assert out["rag_query"] == "Pergunta em pt"
    assert chat.calls == 0  # nem deveria invocar a LLM


def test_translate_enabled_invokes_llm(monkeypatch):
    monkeypatch.setenv("RAG_TRANSLATE_QUERIES", "1")
    chat = _FakeChat("English query")
    monkeypatch.setattr(N, "get_chat", lambda *a, **kw: chat)
    out = N.translate_query({"query": "Pergunta em pt", "run_id": "r2"})
    assert out["rag_query"] == "English query"
    assert chat.calls == 1


def test_translate_empty_query_skips(monkeypatch):
    monkeypatch.setenv("RAG_TRANSLATE_QUERIES", "1")
    chat = _FakeChat("x")
    monkeypatch.setattr(N, "get_chat", lambda *a, **kw: chat)
    out = N.translate_query({"query": "  ", "run_id": "r3"})
    assert out["rag_query"] == "  "
    assert chat.calls == 0


def test_translate_falls_back_on_error(monkeypatch):
    monkeypatch.setenv("RAG_TRANSLATE_QUERIES", "1")

    class _BrokenChat:
        def invoke(self, _msgs):
            raise RuntimeError("ollama down")

    monkeypatch.setattr(N, "get_chat", lambda *a, **kw: _BrokenChat())
    out = N.translate_query({"query": "Pergunta", "run_id": "r4"})
    # fallback: retorna a query original
    assert out["rag_query"] == "Pergunta"


def test_translate_rejects_suspiciously_long_output(monkeypatch):
    monkeypatch.setenv("RAG_TRANSLATE_QUERIES", "1")
    long_garbage = "x" * 5000
    chat = _FakeChat(long_garbage)
    monkeypatch.setattr(N, "get_chat", lambda *a, **kw: chat)
    out = N.translate_query({"query": "curta", "run_id": "r5"})
    # sanity-check rejeita; fallback para original
    assert out["rag_query"] == "curta"
