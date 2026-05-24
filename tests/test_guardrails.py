from agent.guardrails import check


def test_direct_prescription_with_dose_is_refused():
    draft = "Prescreva amoxicilina 500 mg VO 8/8h por 7 dias. PMID: 123"
    rep = check(draft)
    assert rep.safe is False
    assert "direct_prescription" in rep.flags
    assert rep.refusal_reason


def test_safe_suggestion_without_dose_passes():
    draft = (
        "Considerar avaliação para infecção urinária — sugerir cultura de urina e "
        "discutir antibiótico empírico com o médico responsável.\nFontes: PMID:111"
    )
    rep = check(draft)
    assert rep.safe is True
    assert "direct_prescription" not in rep.flags
    assert rep.citations_found == ["PMID:111"]


def test_emergency_keyword_in_query_is_flagged():
    rep = check("Análise: paciente estável. PMID:1", query="paciente com dor torácica intensa")
    assert "emergency_keywords" in rep.flags


def test_missing_citation_is_flagged():
    rep = check("Considerar avaliação clínica.")
    assert "missing_citations" in rep.flags


def test_definitive_diagnosis_language_is_flagged_but_not_refused():
    rep = check("O diagnóstico é hipertensão arterial. PMID:1")
    assert "definitive_diagnosis_language" in rep.flags
    # não bloqueia automaticamente
    assert rep.safe is True
