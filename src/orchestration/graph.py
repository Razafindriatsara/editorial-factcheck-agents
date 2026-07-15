"""
LangGraph orchestration of the editorial agent crew.

State flows through three nodes in sequence:

    research_and_check -> ethics_review -> draft

research/fact_check run once per claim (fan-out inside the node); the graph
itself is intentionally a simple pipeline rather than a branching graph,
because editorial fact-checking is a naturally linear workflow - every claim
must be researched and checked before the fairness review can look at the
set as a whole. Modeling it as an explicit LangGraph StateGraph (rather than
a hand-rolled for-loop) keeps the door open for future branches, e.g. a
"needs human review" edge that routes back to a human-in-the-loop node.

The LLM client and audit trail are bound into the node closures at graph-
build time rather than carried in the graph state: LangGraph state channels
are meant for serializable data, not live client objects, so `build_graph`
takes them as parameters instead of smuggling them through the state dict.
"""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, StateGraph

from src.agents.draft_agent import EditorialReport, compile_report
from src.agents.ethics_bias_agent import EthicsReview, review
from src.agents.fact_check_agent import FactCheckResult, fact_check
from src.agents.research_agent import research
from src.audit.audit_trail import AuditTrail
from src.llm.client import LLMClient, get_llm_client


class GraphState(TypedDict, total=False):
    claims: list[str]
    fact_check_results: list[FactCheckResult]
    ethics_review: EthicsReview
    report: EditorialReport


def build_graph(llm: LLMClient, audit: AuditTrail):
    def _research_node(state: GraphState) -> GraphState:
        results = []
        for claim in state["claims"]:
            evidence = research(claim)
            audit.record("research", {
                "claim": claim,
                "evidence_sources": [e.source_id for e in evidence],
            })
            fc = fact_check(claim, evidence, llm)
            audit.record("fact_check", {
                "claim": claim,
                "verdict": fc.verdict,
                "reasoning": fc.reasoning,
                "sources": fc.sources,
            })
            results.append(fc)
        return {"fact_check_results": results}

    def _ethics_node(state: GraphState) -> GraphState:
        ethics = review(state["fact_check_results"], llm)
        audit.record("ethics_review", {"flags": ethics.flags})
        return {"ethics_review": ethics}

    def _draft_node(state: GraphState) -> GraphState:
        report = compile_report(state["fact_check_results"], state["ethics_review"])
        audit.record("draft", {"status": "compiled"})
        return {"report": report}

    graph = StateGraph(GraphState)
    graph.add_node("research_and_check", _research_node)
    graph.add_node("ethics_review", _ethics_node)
    graph.add_node("draft", _draft_node)

    graph.set_entry_point("research_and_check")
    graph.add_edge("research_and_check", "ethics_review")
    graph.add_edge("ethics_review", "draft")
    graph.add_edge("draft", END)

    return graph.compile()


def run_pipeline(claims: list[str], llm: LLMClient | None = None,
                  audit: AuditTrail | None = None) -> tuple[EditorialReport, AuditTrail]:
    """Convenience entry point used by the API, the eval script and tests."""
    llm = llm or get_llm_client()
    audit = audit or AuditTrail()

    app = build_graph(llm, audit)
    final_state = app.invoke({"claims": claims})
    return final_state["report"], audit
