"""
MCP server exposing the editorial RAG retriever as a standard MCP tool.

This lets the *same* retrieval tool used internally by the LangGraph agent
crew be plugged into any other MCP-compatible host (Claude Desktop, another
agent framework, an editor plugin, ...) without any code duplication -
exactly the "tool orchestration via MCP" pattern from the IBM Agentic AI
curriculum.

Run standalone:
    python -m src.tools.mcp_server

Then point any MCP client at this process over stdio.
"""
from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from src.tools.retriever_tool import retrieve_evidence

mcp = FastMCP("editorial-retriever")


@mcp.tool()
def search_editorial_sources(claim: str, k: int = 3) -> list[dict]:
    """
    Search the trusted editorial source corpus for evidence relevant to a claim.

    Args:
        claim: the statement or claim to find evidence for.
        k: number of evidence snippets to return (default 3).

    Returns:
        A list of {source_id, text, score} objects, most relevant first.
    """
    docs = retrieve_evidence(claim, k=k)
    return [{"source_id": d.source_id, "text": d.text, "score": d.score} for d in docs]


if __name__ == "__main__":
    mcp.run()
