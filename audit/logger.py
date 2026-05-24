"""Audit logger JSONL append-only.

- `audit_event`: linha por evento (nó do grafo, tool call, guardrail decision...).
- `audit_trace`: payload completo do prompt/resposta — vai pra arquivo separado
  para o log principal não estourar de tamanho e ficar fácil de inspecionar.

Estrutura do registro:
    {"run_id": "...", "ts": "ISO-8601 UTC", "node": "...", "event": "...", ...}

Convenção: nunca registrar dados de pacientes além do `patient_id`. Conteúdo de
prompts pode incluir contexto clínico, então fica em `traces-*.jsonl`, separado
do `audit-*.jsonl`, para facilitar controle de acesso/retenção diferenciada.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _log_dir() -> Path:
    d = Path(os.environ.get("LOG_DIR", "./logs")).resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _today_path(prefix: str) -> Path:
    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    return _log_dir() / f"{prefix}-{today}.jsonl"


def new_run_id() -> str:
    return uuid.uuid4().hex[:16]


def _write_jsonl(path: Path, record: dict[str, Any]) -> None:
    record.setdefault("ts", datetime.now(timezone.utc).isoformat())
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def audit_event(run_id: str, node: str, event: str, **fields: Any) -> None:
    """Linha curta no log principal — sem prompts/respostas completas."""
    _write_jsonl(
        _today_path("audit"),
        {"run_id": run_id, "node": node, "event": event, **fields},
    )


def audit_trace(run_id: str, node: str, **fields: Any) -> None:
    """Payload longo (prompt, resposta, contextos) no log de traces."""
    _write_jsonl(
        _today_path("traces"),
        {"run_id": run_id, "node": node, **fields},
    )


@contextmanager
def node_span(run_id: str, node: str, **extra: Any) -> Iterator[dict[str, Any]]:
    """Context manager que mede latência do nó e registra início/fim.

    Uso:
        with node_span(run_id, "fetch_patient", patient_id=pid) as span:
            ...
            span["output_keys"] = ["patient"]
    """
    span: dict[str, Any] = dict(extra)
    started = time.perf_counter()
    audit_event(run_id, node, "start", **extra)
    try:
        yield span
    except Exception as e:  # pragma: no cover - defensivo
        audit_event(
            run_id,
            node,
            "error",
            error_type=type(e).__name__,
            error=str(e),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
        raise
    else:
        audit_event(
            run_id,
            node,
            "end",
            latency_ms=int((time.perf_counter() - started) * 1000),
            **{k: v for k, v in span.items() if k not in extra},
        )
