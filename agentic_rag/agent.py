"""The agent loop: Goal -> Plan -> Retrieve -> Observe -> Replan -> Answer.

The planner decomposes a question into sub-queries and names the document
sections a complete answer needs. After each retrieval round the OBSERVE
step verifies coverage and evidence strength; gaps trigger a replan with
targeted follow-up queries instead of a confident answer built on
whatever happened to come back first.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .documents import Chunk, chunk_documents, load_documents
from .llm import extractive_answer, llm_answer, llm_available
from .retrieval import TfidfRetriever
from .verify import check_citations, observe

# Question cues -> sections a complete answer should cover.
_SECTION_CUES = {
    "risk": "Risk Factors",
    "revenue": "Revenue",
    "growth": "Revenue",
    "debt": "Liquidity and Debt",
    "liquidity": "Liquidity and Debt",
    "cash": "Liquidity and Debt",
    "outlook": "Outlook",
    "guidance": "Outlook",
    "segment": "Business Segments",
    "business": "Business Overview",
}


@dataclass
class TraceStep:
    stage: str
    detail: str


@dataclass
class AgentResult:
    question: str
    answer: str
    citations: list[str]
    trace: list[TraceStep] = field(default_factory=list)
    rounds: int = 0
    verified: bool = False


def plan(question: str) -> tuple[list[str], list[str]]:
    """Return (sub-queries, required sections) for a question."""
    lowered = question.lower()
    required = sorted({section for cue, section in _SECTION_CUES.items() if cue in lowered})
    sub_queries = [question]
    for section in required:
        sub_queries.append(f"{section} {question}")
    return sub_queries, required


class AgenticRAG:
    def __init__(self, docs_dir: str, max_rounds: int = 3, top_k: int = 5):
        self.chunks = chunk_documents(load_documents(docs_dir))
        self.retriever = TfidfRetriever(self.chunks)
        self.max_rounds = max_rounds
        self.top_k = top_k

    def ask(self, question: str) -> AgentResult:
        trace: list[TraceStep] = [TraceStep("goal", question)]
        sub_queries, required = plan(question)
        trace.append(
            TraceStep(
                "plan",
                f"{len(sub_queries)} sub-queries; required sections: "
                f"{', '.join(required) or 'none inferred'}",
            )
        )

        retrieved: dict[str, Chunk] = {}
        observation = None
        rounds = 0
        queries = list(sub_queries)
        while rounds < self.max_rounds:
            rounds += 1
            for query in queries:
                for chunk, _score in self.retriever.search(query, top_k=self.top_k):
                    retrieved[chunk.citation_id] = chunk
            current = list(retrieved.values())
            observation = observe(question, required, current)
            trace.append(
                TraceStep(
                    "observe",
                    f"round {rounds}: {len(current)} chunks, evidence "
                    f"{observation.evidence_ratio:.0%}"
                    + (f"; {'; '.join(observation.notes)}" if observation.notes else "; coverage OK"),
                )
            )
            if observation.ok:
                break
            # Replan: aim follow-up queries straight at what is missing.
            queries = [f"{section} details figures" for section in observation.missing_sections]
            if not queries:
                # Coverage is fine but evidence is weak: broaden with the
                # required sections' own vocabulary.
                queries = [" ".join(required) + " cash debt notes facility"]
            trace.append(TraceStep("replan", f"targeted queries: {queries}"))
            # Stagnation guard: if a replan round adds no new chunks, the
            # corpus simply does not contain more — answer with what we
            # have and let `verified` stay False rather than loop forever.
            before = len(retrieved)
            for query in queries:
                for chunk, _score in self.retriever.search(query, top_k=self.top_k):
                    retrieved[chunk.citation_id] = chunk
            if len(retrieved) == before:
                trace.append(TraceStep("observe", "no new evidence available; stopping loop"))
                break

        ranked = self.retriever.search(question, top_k=self.top_k)
        evidence = [chunk for chunk, _ in ranked] or list(retrieved.values())[: self.top_k]
        # Keep required-section chunks in the evidence set even if the raw
        # question ranked them lower — coverage was the point of the loop.
        seen = {c.citation_id for c in evidence}
        for chunk in retrieved.values():
            if chunk.section in required and chunk.citation_id not in seen:
                evidence.append(chunk)

        answer = llm_answer(question, evidence) if llm_available() else extractive_answer(question, evidence)
        cited = re.findall(r"\[([^\]]+#[^\]]+)\]", answer)
        invalid = check_citations(cited, evidence)
        if invalid:
            for cid in invalid:
                answer = answer.replace(f"[{cid}]", "[citation removed: unverified]")
            trace.append(TraceStep("verify", f"stripped invalid citations: {invalid}"))
        else:
            trace.append(TraceStep("verify", f"all {len(cited)} citations verified"))

        return AgentResult(
            question=question,
            answer=answer,
            citations=[c for c in cited if c not in invalid],
            trace=trace,
            rounds=rounds,
            verified=bool(observation and observation.ok and not invalid),
        )
