# Architecture

```mermaid
flowchart TD
    A[Draft claims\nfrom an article] --> B[Research Agent]
    B -->|RAG query| C[(Chroma vector store\nTF-IDF over trusted corpus)]
    C --> B
    B --> D[Fact-Check Agent]
    D -->|SUPPORTED / REFUTED / NOT_ENOUGH_EVIDENCE\n+ reasoning + source ids| E[Ethics & Bias Agent]
    E -->|fairness flags| F[Draft Agent]
    F --> G[Editorial report\nmarkdown + structured JSON]
    B -.audit.-> H[(Audit Trail\nJSONL per run)]
    D -.audit.-> H
    E -.audit.-> H
    F -.audit.-> H
    G --> I[FastAPI /verify]
    C -. also exposed via .-> J[MCP server\nsearch_editorial_sources tool]
```

LangGraph wires `research_and_check -> ethics_review -> draft` as an explicit
`StateGraph` (`src/orchestration/graph.py`). Modelling it as a graph rather
than a plain function call keeps the door open for future branches, e.g. an
edge that routes low-confidence claims to a human-in-the-loop review node
before drafting.

## Why TF-IDF instead of a neural embedder

Chroma's bundled `DefaultEmbeddingFunction` (ONNX MiniLM, English-centric)
was tried first and, on this project's small German-language demo corpus,
ranked an unrelated document above the one containing an almost verbatim
match for the query ("City-Maut"). A small in-house TF-IDF embedding
function (`src/tools/tfidf_embedding.py`) fixed this and raised the eval
accuracy from 50% to 66.7% (see `eval_report.json`), while staying fully
offline, deterministic, and explainable in terms of concrete shared terms -
important for a tool whose output journalists need to be able to trust and
double-check. For a production corpus with more topical variety, a
multilingual sentence embedder (e.g.
`paraphrase-multilingual-MiniLM-L12-v2`) would likely do better; the
retriever is written so that swap is a one-line change.

## Why a mock LLM by default

`LLM_BACKEND=mock` (the default) makes the whole pipeline - retrieval,
fact-checking, ethics review, drafting, the FastAPI endpoint, and the test
suite - runnable with zero API keys and zero network calls, which matters
for CI, for anyone cloning the repo, and for reviewing pull requests
without burning API credits. The mock fact-checker is a simple keyword-
overlap-and-negation heuristic, so it necessarily misses purely semantic
contradictions that don't share a negation word with the claim (e.g. "the
cheapest rents" vs. "the highest rents" - see the eval report for the exact
failure cases). Setting `LLM_BACKEND=anthropic` or `LLM_BACKEND=openai`
swaps in a real model for production-quality reasoning without touching any
other module - `src/llm/client.py` is the only file that knows which
backend is in use.

## Audit trail

Every agent step is written to a JSONL file per run
(`audit_logs/<run_id>.jsonl`), plus a summary (counts per step, counts per
verdict). This is the same "full audit trail with an error report and a
summary" pattern used for the COBOL nightly batch-reconciliation project,
applied to an agent pipeline instead of a mainframe batch job: any verdict a
journalist sees can be traced back to exactly which sources and which agent
step produced it.
