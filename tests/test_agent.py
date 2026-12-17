from pathlib import Path

from agentic_rag import AgenticRAG
from agentic_rag.agent import plan

DOCS = Path(__file__).parent.parent / "sample_docs"


def test_plan_infers_required_sections():
    _queries, required = plan("What are the risk factors and revenue growth?")
    assert "Risk Factors" in required
    assert "Revenue" in required


def test_agent_answers_with_verified_citations():
    agent = AgenticRAG(str(DOCS))
    result = agent.ask("Summarize revenue growth and the main risk factors.")
    assert result.citations, "answer should cite retrieved chunks"
    assert result.verified
    stages = [step.stage for step in result.trace]
    assert stages[0] == "goal"
    assert "observe" in stages
    assert "verify" in stages


def test_agent_replans_when_first_round_is_thin():
    # top_k=1 starves the first round so coverage fails and the loop replans.
    agent = AgenticRAG(str(DOCS), top_k=1)
    result = agent.ask("Revenue, risk factors, debt and liquidity, and outlook?")
    assert result.rounds >= 1
    assert result.answer
