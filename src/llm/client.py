"""
Pluggable LLM client.

The whole pipeline is written against this thin interface so that it can run:
  - fully offline / deterministically (LLM_BACKEND=mock) for tests, CI and demos
    without needing any API key or network access
  - against a real model (LLM_BACKEND=anthropic or openai) for production-quality
    editorial output

This mirrors the "swap the engine, keep the pipeline" pattern used for the
COBOL-to-REST bridge project: the orchestration and business logic never touch
a concrete vendor SDK directly.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    backend: str


class LLMClient:
    """Common interface every backend implements."""

    def complete(self, system: str, prompt: str) -> LLMResponse:
        raise NotImplementedError


class MockLLMClient(LLMClient):
    """
    Deterministic, keyword-driven stand-in for a real LLM.

    It is intentionally simple: it lets the whole multi-agent graph run
    end-to-end in tests/CI/offline demos without any external dependency,
    while producing plausible, inspectable output. Swapping in
    AnthropicLLMClient/OpenAILLMClient later requires no changes anywhere
    else in the codebase.
    """

    NEGATION_WORDS = {"nicht", "kein", "keine", "niemals", "falsch"}

    def complete(self, system: str, prompt: str) -> LLMResponse:
        if "FACT_CHECK_TASK" in system:
            return LLMResponse(self._fact_check(prompt), backend="mock")
        if "ETHICS_BIAS_TASK" in system:
            return LLMResponse(self._ethics_bias(prompt), backend="mock")
        if "DRAFT_TASK" in system:
            return LLMResponse(self._draft(prompt), backend="mock")
        return LLMResponse("MOCK: no rule matched for this task.", backend="mock")

    def _fact_check(self, prompt: str) -> str:
        claim_match = re.search(r"CLAIM:\s*(.+)", prompt)
        evidence_match = re.search(r"EVIDENCE:\s*(.+?)(?:\n\n|$)", prompt, re.DOTALL)
        claim = (claim_match.group(1) if claim_match else "").lower()
        evidence = (evidence_match.group(1) if evidence_match else "").lower()

        if not evidence.strip():
            return "VERDICT: NOT_ENOUGH_EVIDENCE\nREASONING: No relevant source retrieved."

        claim_tokens = set(re.findall(r"[a-zäöüß]+", claim))
        evidence_tokens = set(re.findall(r"[a-zäöüß]+", evidence))
        overlap = claim_tokens & evidence_tokens
        overlap_ratio = len(overlap) / max(len(claim_tokens), 1)

        negated = any(w in evidence for w in self.NEGATION_WORDS)

        if overlap_ratio > 0.35 and not negated:
            return f"VERDICT: SUPPORTED\nREASONING: Evidence shares key terms with the claim ({', '.join(sorted(overlap))})."
        if overlap_ratio > 0.2 and negated:
            return f"VERDICT: REFUTED\nREASONING: Evidence discusses the same topic but contains a negation, suggesting contradiction."
        return "VERDICT: NOT_ENOUGH_EVIDENCE\nREASONING: Insufficient term overlap between claim and retrieved evidence."

    def _ethics_bias(self, prompt: str) -> str:
        flags = []
        text = prompt.lower()
        loaded_terms = ["skandal", "katastrophe", "versagen", "immer", "nie", "alle", "keiner"]
        found = [t for t in loaded_terms if t in text]
        if found:
            flags.append(f"loaded_language: {', '.join(found)}")
        source_ids = set(re.findall(r"source_id:\s*(\S+)", prompt))
        if len(source_ids) == 1:
            flags.append("single_source: only one source used for this claim set")
        if not flags:
            flags.append("none")
        return "FLAGS: " + " | ".join(flags)

    def _draft(self, prompt: str) -> str:
        return "DRAFT: " + prompt[:400].replace("\n", " ")


class AnthropicLLMClient(LLMClient):
    """Thin wrapper around the Anthropic SDK. Requires ANTHROPIC_API_KEY."""

    def __init__(self, model: str = "claude-sonnet-5"):
        import anthropic  # imported lazily so the mock path has zero deps

        self._client = anthropic.Anthropic()
        self._model = model

    def complete(self, system: str, prompt: str) -> LLMResponse:
        msg = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return LLMResponse(msg.content[0].text, backend="anthropic")


class OpenAILLMClient(LLMClient):
    """Thin wrapper around the OpenAI SDK. Requires OPENAI_API_KEY."""

    def __init__(self, model: str = "gpt-4o-mini"):
        import openai  # imported lazily so the mock path has zero deps

        self._client = openai.OpenAI()
        self._model = model

    def complete(self, system: str, prompt: str) -> LLMResponse:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return LLMResponse(resp.choices[0].message.content, backend="openai")


def get_llm_client() -> LLMClient:
    backend = os.environ.get("LLM_BACKEND", "mock").lower()
    if backend == "anthropic":
        return AnthropicLLMClient()
    if backend == "openai":
        return OpenAILLMClient()
    return MockLLMClient()
