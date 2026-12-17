from agentic_rag.documents import Chunk
from agentic_rag.verify import check_citations, evidence_ratio, missing_sections, observe


def chunk(cid, section, text):
    return Chunk(citation_id=cid, source="doc.md", section=section, text=text)


RETRIEVED = [
    chunk("doc.md#revenue:0", "Revenue", "Revenue grew 18 percent on subscription growth."),
    chunk("doc.md#risk-factors:0", "Risk Factors", "Customer concentration is the main risk."),
]


def test_valid_citations_pass():
    assert check_citations(["doc.md#revenue:0"], RETRIEVED) == []


def test_fabricated_citation_is_caught():
    assert check_citations(["doc.md#debt:9"], RETRIEVED) == ["doc.md#debt:9"]


def test_missing_section_detected():
    assert missing_sections(["Revenue", "Liquidity and Debt"], RETRIEVED) == [
        "Liquidity and Debt"
    ]


def test_section_match_is_case_insensitive_substring():
    assert missing_sections(["risk"], RETRIEVED) == []


def test_evidence_ratio_high_for_on_topic():
    assert evidence_ratio("revenue growth subscription", RETRIEVED) > 0.5


def test_evidence_ratio_low_for_off_topic():
    assert evidence_ratio("quantum satellite propulsion", RETRIEVED) == 0.0


def test_observe_ok_when_coverage_and_evidence_good():
    obs = observe("revenue growth and risk", ["Revenue", "Risk Factors"], RETRIEVED)
    assert obs.ok
    assert obs.missing_sections == []


def test_observe_fails_and_reports_missing():
    obs = observe("revenue and debt", ["Revenue", "Liquidity and Debt"], RETRIEVED)
    assert not obs.ok
    assert obs.missing_sections == ["Liquidity and Debt"]
    assert any("Missing" in note for note in obs.notes)


def test_observe_fails_on_empty_retrieval():
    obs = observe("anything", [], [])
    assert not obs.ok
