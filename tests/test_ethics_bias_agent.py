from src.agents.ethics_bias_agent import review
from src.agents.fact_check_agent import FactCheckResult
from src.llm.client import MockLLMClient


def test_flags_contested_claim_presented_as_settled():
    llm = MockLLMClient()
    results = [
        FactCheckResult(claim="X ist wahr.", verdict="NOT_ENOUGH_EVIDENCE", reasoning="...", sources=[]),
    ]
    ethics = review(results, llm)
    assert ethics.needs_editor_attention
    assert any("contested_claim_present" in f for f in ethics.flags)


def test_no_flags_for_clean_supported_claims_with_multiple_sources():
    llm = MockLLMClient()
    results = [
        FactCheckResult(claim="A", verdict="SUPPORTED", reasoning="...", sources=["source_a"]),
        FactCheckResult(claim="B", verdict="SUPPORTED", reasoning="...", sources=["source_b"]),
    ]
    ethics = review(results, llm)
    assert not ethics.needs_editor_attention
