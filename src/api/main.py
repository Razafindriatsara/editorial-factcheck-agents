"""
FastAPI endpoint fronting the agent crew.

Same "modern API in front of the real logic" pattern as the COBOL-to-REST
salary calculator bridge: editorial tools, CMS plugins, or a newsroom
dashboard call this HTTP endpoint; they never need to know whether the
verification behind it is a LangGraph agent crew, a mock, or a future
in-house model.

Run locally:
    uvicorn src.api.main:app --reload
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from src.orchestration.graph import run_pipeline

app = FastAPI(
    title="Editorial Fact-Check & Research Agent Crew",
    description="Multi-agent RAG pipeline that researches, fact-checks and "
                "reviews the editorial fairness of claims for newsroom use.",
    version="0.1.0",
)


class VerifyRequest(BaseModel):
    claims: list[str]


class ClaimResult(BaseModel):
    claim: str
    verdict: str
    reasoning: str
    sources: list[str]


class VerifyResponse(BaseModel):
    report_markdown: str
    claim_results: list[ClaimResult]
    ethics_flags: list[str]
    needs_editor_attention: bool
    audit_run_id: str
    audit_summary: dict


@app.post("/verify", response_model=VerifyResponse)
def verify(request: VerifyRequest) -> VerifyResponse:
    report, audit = run_pipeline(request.claims)
    audit.write()
    return VerifyResponse(
        report_markdown=report.markdown,
        claim_results=[
            ClaimResult(claim=c.claim, verdict=c.verdict, reasoning=c.reasoning, sources=c.sources)
            for c in report.claims
        ],
        ethics_flags=report.ethics.flags,
        needs_editor_attention=report.ethics.needs_editor_attention,
        audit_run_id=audit.run_id,
        audit_summary=audit.summary(),
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
