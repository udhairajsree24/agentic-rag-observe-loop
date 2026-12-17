"""The OBSERVE step: verify retrieval before trusting it.

Most RAG demos retrieve once and generate. This module checks what came
back:

1. Citation check — every citation the answer will use must point at a
   real retrieved chunk.
2. Coverage check — the sections the plan asked for must actually be
   present in the retrieved set; missing sections trigger a replan.
3. Evidence check — retrieved text must share enough vocabulary with the
   question to plausibly answer it (guards against confident answers
   built on irrelevant chunks).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .documents import Chunk
from .retrieval import tokenize


@dataclass
class Observation:
    ok: bool
    missing_sections: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    evidence_ratio: float = 0.0
    notes: list[str] = field(default_factory=list)


def check_citations(cited_ids: list[str], retrieved: list[Chunk]) -> list[str]:
    """Return citation ids that do not exist in the retrieved set."""
    valid = {chunk.citation_id for chunk in retrieved}
    return [cid for cid in cited_ids if cid not in valid]


def missing_sections(required: list[str], retrieved: list[Chunk]) -> list[str]:
    """Required section titles (case-insensitive substring) absent from retrieval."""
    present = [chunk.section.lower() for chunk in retrieved]
    return [
        req for req in required
        if not any(req.lower() in section for section in present)
    ]


def evidence_ratio(question: str, retrieved: list[Chunk]) -> float:
    """Fraction of question content-words that appear in retrieved text."""
    q_terms = set(tokenize(question))
    if not q_terms:
        return 0.0
    corpus_terms: set[str] = set()
    for chunk in retrieved:
        corpus_terms.update(tokenize(chunk.text))
    return round(len(q_terms & corpus_terms) / len(q_terms), 3)


def observe(
    question: str,
    required_sections: list[str],
    retrieved: list[Chunk],
    min_evidence: float = 0.35,
) -> Observation:
    missing = missing_sections(required_sections, retrieved)
    ratio = evidence_ratio(question, retrieved)
    notes: list[str] = []
    if missing:
        notes.append(f"Missing required sections: {', '.join(missing)}")
    if ratio < min_evidence:
        notes.append(
            f"Weak evidence: only {ratio:.0%} of question terms found in retrieved text"
        )
    if not retrieved:
        notes.append("Retrieval returned nothing")
    return Observation(
        ok=not missing and ratio >= min_evidence and bool(retrieved),
        missing_sections=missing,
        evidence_ratio=ratio,
        notes=notes,
    )
