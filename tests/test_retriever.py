from src.tools.retriever_tool import retrieve_evidence


def test_retrieval_returns_relevant_source():
    docs = retrieve_evidence("Wie funktioniert der EU AI Act mit Risikokategorien?", k=3)
    assert docs, "expected at least one retrieved document"
    assert any(d.source_id == "eu_ai_act" for d in docs)


def test_retrieval_scores_are_ordered():
    docs = retrieve_evidence("Muenchen U-Bahn Ausbau", k=3)
    scores = [d.score for d in docs]
    assert scores == sorted(scores, reverse=True)
