"""Run the agent against the bundled sample documents.

Usage:
    python demo.py
    python demo.py "What are the main risk factors and revenue growth drivers?"
"""

import sys
from pathlib import Path

from agentic_rag import AgenticRAG

DEFAULT_QUESTION = (
    "Summarize the revenue growth, main risk factors, and debt position. "
    "What is the outlook?"
)


def main() -> None:
    question = " ".join(sys.argv[1:]) or DEFAULT_QUESTION
    docs = Path(__file__).parent / "sample_docs"
    agent = AgenticRAG(str(docs))
    result = agent.ask(question)

    print(f"Q: {result.question}\n")
    print("--- agent trace ---")
    for step in result.trace:
        print(f"[{step.stage:>7}] {step.detail}")
    print(f"\n--- answer (rounds: {result.rounds}, verified: {result.verified}) ---")
    print(result.answer)
    print("\ncitations:", ", ".join(result.citations) or "none")


if __name__ == "__main__":
    main()
