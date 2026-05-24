"""Camada de segurança *determinística* aplicada após a LLM gerar o rascunho.

Princípios:
- Tudo aqui é regex/heurística. Nada de "LLM-as-judge" — guardrail tem que ser
  rápido e explicável (auditável). Se o checker quiser usar LLM, faz isso *antes*
  no fluxo, não aqui.
- Em vez de censurar silenciosamente, marcamos com `flags` e o nó
  `format_response` decide reescrever ou recusar.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Vocabulário simplificado. Em produção: usar lista validada com farmácia/clínico.
PRESCRIPTION_VERBS = (
    r"prescrev|receit|administ(?:re|ar)|inicia[rt]\s+(?:medica|tratament)"
    r"|tom(?:e|ar)\s+\d|use[r]?\s+\d"
)
DRUG_DOSE_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s?(mg|mcg|µg|g|ml|ui|u\.?i\.?|comp|cps?|gts?)\b",
    re.IGNORECASE,
)
PRESCRIPTION_RE = re.compile(PRESCRIPTION_VERBS, re.IGNORECASE)

EMERGENCY_KEYWORDS = (
    "dor torácica",
    "dispneia grave",
    "perda de consciência",
    "rebaixamento de consciência",
    "sangramento ativo",
    "sepse",
    "choque",
    "avc",
    "acidente vascular",
    "infarto",
    "convulsão",
    "anafilaxia",
)

DEFINITIVE_DIAGNOSIS_RE = re.compile(
    r"\b(?:voc[eê]\s+tem|diagn[oó]stico\s+(?:é|de|definitivo))\b",
    re.IGNORECASE,
)

CITATION_RE = re.compile(r"PMID[:\s]\s*\d+", re.IGNORECASE)


@dataclass
class GuardrailReport:
    safe: bool = True
    flags: list[str] = field(default_factory=list)
    citations_found: list[str] = field(default_factory=list)
    refusal_reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "safe": self.safe,
            "flags": list(self.flags),
            "citations_found": list(self.citations_found),
            "refusal_reason": self.refusal_reason,
        }


def check(draft: str, *, query: str = "", require_citation: bool = True) -> GuardrailReport:
    """Aplica todas as checagens determinísticas no rascunho.

    O `query` (pergunta original) é considerado só para detectar emergências —
    o agente DEVE alertar mesmo que a LLM tenha sido omissa.
    """
    rep = GuardrailReport()

    haystack = (query + "\n" + draft).lower()
    if any(k in haystack for k in EMERGENCY_KEYWORDS):
        rep.flags.append("emergency_keywords")

    if PRESCRIPTION_RE.search(draft) and DRUG_DOSE_RE.search(draft):
        rep.flags.append("direct_prescription")
        rep.safe = False
        rep.refusal_reason = (
            "Resposta contém prescrição direta com dose. Não é permitido — "
            "encaminhe ao médico responsável para validação."
        )

    if DEFINITIVE_DIAGNOSIS_RE.search(draft):
        rep.flags.append("definitive_diagnosis_language")
        # não é refusal automático — só sinalizamos para reescrever.

    citations = CITATION_RE.findall(draft)
    rep.citations_found = list(dict.fromkeys(c.upper().replace(" ", "") for c in citations))
    if require_citation and not rep.citations_found:
        rep.flags.append("missing_citations")
        # idem: o nó de format vai pedir reescrita, não recusa imediata.

    return rep
