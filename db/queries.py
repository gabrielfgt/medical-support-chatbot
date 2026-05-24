"""Acessores parametrizados ao SQLite.

Importante: todas as funções usam placeholders `?` — *nunca* aceitar SQL livre
ou interpolar strings. Isto é a primeira camada de defesa contra injeção que o
agente possa tentar (via tool calls maliciosos ou prompts adversariais).
"""
from __future__ import annotations

from typing import Any

from db.connection import get_connection


def get_patient(patient_id: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, name, dob, sex, allergies, chronic_conditions "
            "FROM patients WHERE id = ?;",
            (patient_id,),
        ).fetchone()
    return dict(row) if row else None


def list_pending_exams(patient_id: str) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, exam_type, requested_at, status, critical "
            "FROM exams WHERE patient_id = ? AND status = 'pending' "
            "ORDER BY critical DESC, requested_at ASC;",
            (patient_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def list_recent_exams(patient_id: str, limit: int = 10) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, exam_type, requested_at, status, result, critical "
            "FROM exams WHERE patient_id = ? "
            "ORDER BY requested_at DESC LIMIT ?;",
            (patient_id, int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


def list_prescriptions(patient_id: str) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT drug, dose, prescribed_by, prescribed_at "
            "FROM prescriptions WHERE patient_id = ? "
            "ORDER BY prescribed_at DESC;",
            (patient_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def create_alert(patient_id: str, severity: str, message: str) -> int:
    allowed = {"low", "medium", "high", "critical"}
    if severity not in allowed:
        raise ValueError(f"severity inválido: {severity}")
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO alerts (patient_id, severity, message) VALUES (?, ?, ?);",
            (patient_id, severity, message),
        )
        conn.commit()
        return int(cur.lastrowid or 0)


def list_alerts(patient_id: str) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, severity, message, created_at FROM alerts "
            "WHERE patient_id = ? ORDER BY created_at DESC;",
            (patient_id,),
        ).fetchall()
    return [dict(r) for r in rows]
