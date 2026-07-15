"""Draft agent: compiles the final editorial report from fact-check + ethics results."""
from __future__ import annotations

from dataclasses import dataclass

from src.agents.ethics_bias_agent import EthicsReview
from src.agents.fact_check_agent import FactCheckResult


@dataclass
class EditorialReport:
    claims: list[FactCheckResult]
    ethics: EthicsReview
    markdown: str


def compile_report(claims: list[FactCheckResult], ethics: EthicsReview) -> EditorialReport:
    lines = ["# Editorial Fact-Check Report", ""]

    lines.append("## Claim-by-claim verdicts")
    for c in claims:
        sources = ", ".join(c.sources) if c.sources else "none"
        lines.append(f"- **{c.claim}**")
        lines.append(f"  - Verdict: `{c.verdict}`")
        lines.append(f"  - Reasoning: {c.reasoning}")
        lines.append(f"  - Sources: {sources}")

    lines.append("")
    lines.append("## Editorial fairness review")
    if ethics.flags:
        for f in ethics.flags:
            lines.append(f"- ⚠️ {f}")
    else:
        lines.append("- No fairness flags raised.")

    lines.append("")
    status = "NEEDS EDITOR REVIEW" if ethics.needs_editor_attention else "READY"
    lines.append(f"## Status: {status}")

    return EditorialReport(claims=claims, ethics=ethics, markdown="\n".join(lines))
