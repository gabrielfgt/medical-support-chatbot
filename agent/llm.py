"""Adapter ChatOllama isolado para facilitar troca de backend nos testes."""
from __future__ import annotations

import os
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama


@lru_cache(maxsize=4)
def get_chat(model: str | None = None, temperature: float = 0.2) -> BaseChatModel:
    model = model or os.environ.get("OLLAMA_MODEL", "gemma4:e2b")
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=temperature,
        num_ctx=4096,
    )
