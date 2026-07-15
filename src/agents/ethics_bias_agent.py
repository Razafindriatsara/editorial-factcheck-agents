"""
Ethics & Bias agent.

Newsrooms need more than "is this claim technically true" - they need to know
whether a piece is *fairly reported*: is it relying on a single source, does
it use loaded language, does it present a contested topic one-sidedly. This
agent operationalises a few concrete, checkable proxies for these editorial-
ethics questions (source diversity, loaded language, one-sidedness on
contested claims).

The underlying judgment calls - what counts as "loaded", when a topic counts
as "contested", how much source diversity is "enough" - are genuinely
philosophical questions (epistemology of testimony, ethics of representation).
This module keeps the heuristics deliberately simple and inspectable so that
a human editor can see exactly why a flag was raised, rather than trusting an
opaque bias score.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.agents.fact_check_agent import FactCheckResult
from src.llm.client import LLMClient

SYSTEM_PROMPT = """ETHICS_BIAS_TASK
You review a set of fact-checked claims about a news draft for editorial
fairness. Flag: (1) reliance on a single source across contested claims,
(2) loaded or inflammatory language, (3) one-sided framing of a claim that
has NOT_ENOUGH_EVIDENCE or REFUTED status but is presented as settled.
Respond strictly as:
FLAGS: <flag1> | <flag2> | ... (or "none")
"""

CONTESTED_VERDICTS = {"NOT_ENOUGH_EVIDENCE", "REFUTED"}


@dataclass
class EthicsReview:
    flags: list[str]
    needs_editor_attention: bool


def _build_prompt(results: list[FactCheckResult]) -> str:
    lines = []
    for r in results:
        source_str = ", ".join(f"source_id: {s}" for s in r.sources) or "source_id: none"
        lines.append(f"CLAIM: {r.claim}\nVERDICT: {r.verdict}\n{source_str}\n")
    return "\n".join(lines)


def review(results: list[FactCheckResult], llm: LLMClient) -> EthicsReview:
    prompt = _build_prompt(results)
    response = llm.complete(SYSTEM_PROMPT, prompt)

    raw = response.text.split("FLAGS:", 1)[-1].strip()
    flags = [f.strip() for f in raw.split("|") if f.strip() and f.strip().lower() != "none"]

    contested_unflagged = any(r.verdict in CONTESTED_VERDICTS for r in results)
    if contested_unflagged:
        flags.append("contested_claim_present: at least one claim is unsupported or refuted "
                      "and should not be presented to readers as settled fact")

    return EthicsReview(flags=flags, needs_editor_attention=bool(flags))
