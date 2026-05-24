from __future__ import annotations

import json
import os
from pathlib import Path

from audit import logger as al


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_node_span_writes_start_and_end():
    run_id = al.new_run_id()
    with al.node_span(run_id, "test_node", input_keys=["a"]) as span:
        span["output_keys"] = ["b"]

    files = sorted(Path(os.environ["LOG_DIR"]).glob("audit-*.jsonl"))
    assert files
    records = _read_jsonl(files[0])
    events = [r["event"] for r in records if r["run_id"] == run_id]
    assert events == ["start", "end"]
    end_rec = next(r for r in records if r["run_id"] == run_id and r["event"] == "end")
    assert "latency_ms" in end_rec
    assert end_rec["output_keys"] == ["b"]


def test_traces_go_to_separate_file():
    run_id = al.new_run_id()
    al.audit_trace(run_id, "reason_llm", prompt="hello", response="hi")
    trace_files = sorted(Path(os.environ["LOG_DIR"]).glob("traces-*.jsonl"))
    assert trace_files
    records = _read_jsonl(trace_files[0])
    assert any(r["run_id"] == run_id and r.get("prompt") == "hello" for r in records)
