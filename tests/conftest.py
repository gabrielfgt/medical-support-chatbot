from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Garante que imports `from db ...` funcionem ao rodar `pytest` da raiz.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _isolate_paths(tmp_path, monkeypatch):
    """Isola DB/logs/chroma por teste — sem efeitos colaterais no projeto."""
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "medical.db"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    # Mantém pastas válidas
    for sub in ("logs", "chroma"):
        (tmp_path / sub).mkdir(exist_ok=True)
    yield
