import pytest

from db.seed import seed
from db import queries as q
from agent.tools import (
    create_alert,
    get_patient,
    list_pending_exams,
    list_recent_prescriptions,
)


@pytest.fixture(autouse=True)
def _seed():
    seed()
    yield


def test_get_patient_returns_dict():
    p = get_patient.invoke({"patient_id": "P001"})
    assert p is not None
    assert p["id"] == "P001"
    # nomes são anonimizados (prefixo [SINT])
    assert p["name"].startswith("[SINT]")


def test_get_patient_unknown_returns_none():
    assert get_patient.invoke({"patient_id": "P999"}) is None


def test_list_pending_exams_returns_list_and_sorts_critical_first():
    exams = list_pending_exams.invoke({"patient_id": "P001"})
    assert isinstance(exams, list)
    # se houver crítico, vem antes
    if any(e["critical"] for e in exams):
        assert exams[0]["critical"] == 1


def test_create_alert_inserts_and_returns_id():
    aid = create_alert.invoke(
        {"patient_id": "P001", "severity": "medium", "message": "teste"}
    )
    assert isinstance(aid, int) and aid > 0
    alerts = q.list_alerts("P001")
    assert any(a["id"] == aid for a in alerts)


def test_list_recent_prescriptions_returns_list():
    assert isinstance(list_recent_prescriptions.invoke({"patient_id": "P001"}), list)


def test_create_alert_rejects_bad_severity():
    with pytest.raises(Exception):
        create_alert.invoke(
            {"patient_id": "P001", "severity": "explosive", "message": "x"}
        )
