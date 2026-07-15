from src.agents.fact_check_agent import fact_check
from src.llm.client import MockLLMClient
from src.tools.retriever_tool import RetrievedDocument


def test_supported_when_evidence_overlaps_claim():
    llm = MockLLMClient()
    evidence = [RetrievedDocument(source_id="doc1", text="Der EU AI Act verfolgt einen risikobasierten Ansatz.", score=0.9)]
    result = fact_check("Der EU AI Act verfolgt einen risikobasierten Ansatz zur Regulierung.", evidence, llm)
    assert result.verdict == "SUPPORTED"
    assert "doc1" in result.sources


def test_not_enough_evidence_when_no_evidence_retrieved():
    llm = MockLLMClient()
    result = fact_check("Irgendeine Behauptung ohne Beleg.", [], llm)
    assert result.verdict == "NOT_ENOUGH_EVIDENCE"


def test_refuted_when_evidence_negates_claim():
    llm = MockLLMClient()
    evidence = [RetrievedDocument(
        source_id="dementi",
        text="Die Stadt hat keine Plaene, eine City-Maut einzufuehren. Berichte dazu sind nicht zutreffend.",
        score=0.8,
    )]
    result = fact_check("Die Stadt fuehrt eine City-Maut ein.", evidence, llm)
    assert result.verdict == "REFUTED"
