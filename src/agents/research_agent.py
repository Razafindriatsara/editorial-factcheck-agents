"""Research agent: retrieves evidence for a single claim via the RAG retriever tool."""
from __future__ import annotations

from src.tools.retriever_tool import RetrievedDocument, retrieve_evidence


def research(claim: str, k: int = 3) -> list[RetrievedDocument]:
    """Return the top-k evidence snippets for a claim, most relevant first."""
    return retrieve_evidence(claim, k=k)
