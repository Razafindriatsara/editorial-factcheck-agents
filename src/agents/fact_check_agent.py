"""Fact-check agent: classifies a claim as SUPPORTED / REFUTED / NOT_ENOUGH_EVIDENCE."""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.llm.client import LLMClient
from src.tools.retriever_tool import RetrievedDocument

SYSTEM_PROMPT = """FACT_CHECK_TASK
You are a careful newsroom fact-checker. You are given a CLAIM and a set of
EVIDENCE snippets retrieved from trusted sources. Decide whether the claim is
SUPPORTED, REFUTED, or NOT_ENOUGH_EVIDENCE, and explain why in one sentence,
citing which evidence you relied on. Never invent evidence that was not
provided. If evidence is empty or irrelevant, answer NOT_ENOUGH_EVIDENCE.
Respond strictly in the format:
VERDICT: <SUPPORTED|REFUTED|NOT_ENOUGH_EVIDENCE>
REASONING: <one sentence>
"""


@dataclass
class FactCheckResult:
    claim: str
    verdict: str
    reasoning: str
    sources: list[str]


def _format_evidence(evidence: list[RetrievedDocument]) -> str:
    if not evidence:
        return ""
    lines = []
    for d in evidence:
        lines.append(f"[source_id: {d.source_id}] {d.text}")
    return "\n".join(lines)


def fact_check(claim: str, evidence: list[RetrievedDocument], llm: LLMClient) -> FactCheckResult:
    prompt = f"CLAIM: {claim}\n\nEVIDENCE:\n{_format_evidence(evidence)}\n"
    response = llm.complete(SYSTEM_PROMPT, prompt)

    verdict_match = re.search(r"VERDICT:\s*(SUPPORTED|REFUTED|NOT_ENOUGH_EVIDENCE)", response.text)
    reasoning_match = re.search(r"REASONING:\s*(.+)", response.text)

    verdict = verdict_match.group(1) if verdict_match else "NOT_ENOUGH_EVIDENCE"
    reasoning = reasoning_match.group(1).strip() if reasoning_match else response.text.strip()

    return FactCheckResult(
        claim=claim,
        verdict=verdict,
        reasoning=reasoning,
        sources=[d.source_id for d in evidence],
    )
