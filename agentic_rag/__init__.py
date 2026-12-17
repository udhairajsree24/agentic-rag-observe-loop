"""Agentic RAG with an observe/verify loop.

Goal -> Plan -> Retrieve -> Observe (verify citations, detect missing
sections) -> Replan -> Answer with citations.
"""

from .agent import AgentResult, AgenticRAG
from .documents import Chunk, Document, load_documents
from .retrieval import TfidfRetriever
from .verify import Observation, observe

__all__ = [
    "AgentResult",
    "AgenticRAG",
    "Chunk",
    "Document",
    "Observation",
    "TfidfRetriever",
    "load_documents",
    "observe",
]
