"""Popula o SQLite com pacientes/exames/prescrições sintéticos (pt-BR via Faker).

Determinístico (seed fixo) para que demonstrações e testes sejam reproduzíveis.
Todos os dados são fictícios; não há qualquer informação real de pacientes.
"""
from __future__ import annotations

import random
from datetime import date, timedelta

from faker import Faker

from db.connection import get_connection, init_schema

SEED = 42
N_PATIENTS = 20

EXAM_TYPES = [
    "Hemograma completo",
    "Glicemia de jejum",
    "TSH",
    "Creatinina sérica",
    "Eletrocardiograma",
    "Radiografia de tórax",
    "Tomografia de crânio",
    "Cultura de urina",
    "PCR (proteína C reativa)",
    "Painel lipídico",
]

CHRONIC_CONDITIONS = [
    "hipertensão",
    "diabetes tipo 2",
    "asma",
    "DPOC",
    "hipotireoidismo",
    "depressão",
    "fibrilação atrial",
    "doença renal crônica",
]

ALLERGIES = ["nenhuma", "penicilina", "AAS", "dipirona", "iodo", "látex"]

DRUGS = [
    ("Losartana", "50mg 1x/dia"),
    ("Metformina", "850mg 2x/dia"),
    ("Sinvastatina", "20mg 1x/dia à noite"),
    ("Salbutamol spray", "100mcg SOS"),
    ("Levotiroxina", "50mcg 1x/dia em jejum"),
    ("Omeprazol", "20mg 1x/dia"),
    ("Sertralina", "50mg 1x/dia"),
]


def _anonymize_name(faker: Faker) -> str:
    """Gera nome fictício marcado como sintético (defesa em profundidade)."""
    return f"[SINT] {faker.first_name()} {faker.last_name()}"


def seed() -> dict:
    init_schema()
    rng = random.Random(SEED)
    faker = Faker("pt_BR")
    Faker.seed(SEED)

    today = date.today()

    patients: list[tuple] = []
    exams: list[tuple] = []
    prescriptions: list[tuple] = []

    for i in range(1, N_PATIENTS + 1):
        pid = f"P{i:03d}"
        sex = rng.choice(["F", "M"])
        # idade entre 18 e 88 anos
        dob = today - timedelta(days=rng.randint(18 * 365, 88 * 365))
        chronic = rng.sample(CHRONIC_CONDITIONS, k=rng.randint(0, 3))
        allergy = rng.choice(ALLERGIES)
        patients.append(
            (
                pid,
                _anonymize_name(faker),
                dob.isoformat(),
                sex,
                allergy,
                ",".join(chronic),
            )
        )

        # 2-5 exames por paciente; ao menos 1 pending; alguns críticos
        n_exams = rng.randint(2, 5)
        for _ in range(n_exams):
            exam_type = rng.choice(EXAM_TYPES)
            requested = today - timedelta(days=rng.randint(0, 30))
            status = rng.choices(
                ["pending", "done", "cancelled"], weights=[0.5, 0.4, 0.1]
            )[0]
            result = None
            critical = 0
            if status == "done":
                # Resultado fictício curto
                result = rng.choice(
                    [
                        "dentro dos parâmetros de referência",
                        "leve alteração — reavaliar em 30 dias",
                        "alteração significativa — encaminhar especialista",
                    ]
                )
                if "significativa" in result:
                    critical = 1
            elif status == "pending":
                # Algumas pendências marcadas como críticas (suspeita de urgência)
                critical = 1 if rng.random() < 0.15 else 0
            exams.append((pid, exam_type, requested.isoformat(), status, result, critical))

        # 0-3 prescrições por paciente
        for _ in range(rng.randint(0, 3)):
            drug, dose = rng.choice(DRUGS)
            prescribed_at = today - timedelta(days=rng.randint(0, 90))
            prescriptions.append(
                (
                    pid,
                    drug,
                    dose,
                    f"Dr(a). {faker.last_name()}",
                    prescribed_at.isoformat(),
                )
            )

    with get_connection() as conn:
        # Limpa para garantir idempotência do seed.
        for table in ("alerts", "prescriptions", "exams", "patients", "audit_log"):
            conn.execute(f"DELETE FROM {table};")
        conn.executemany(
            "INSERT INTO patients (id, name, dob, sex, allergies, chronic_conditions) "
            "VALUES (?, ?, ?, ?, ?, ?);",
            patients,
        )
        conn.executemany(
            "INSERT INTO exams (patient_id, exam_type, requested_at, status, result, critical) "
            "VALUES (?, ?, ?, ?, ?, ?);",
            exams,
        )
        conn.executemany(
            "INSERT INTO prescriptions (patient_id, drug, dose, prescribed_by, prescribed_at) "
            "VALUES (?, ?, ?, ?, ?);",
            prescriptions,
        )
        conn.commit()

    summary = {
        "patients": len(patients),
        "exams": len(exams),
        "prescriptions": len(prescriptions),
    }
    return summary


if __name__ == "__main__":
    s = seed()
    print(f"Seed concluído: {s}")
