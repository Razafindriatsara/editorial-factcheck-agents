# Editorial Fact-Check & Research Agent Crew

A multi-agent RAG pipeline that researches, fact-checks, and reviews the
editorial fairness of claims in a news draft - built as a focused portfolio
project for AI-agent roles in newsroom/editorial contexts (e.g. an AI Lab
supporting redaktionelle Arbeitsabläufe with agents and automation).

Given a list of claims (e.g. extracted from a draft article), the crew:

1. **Research Agent** - retrieves relevant evidence from a trusted-source
   corpus via a RAG retriever (Chroma vector store).
2. **Fact-Check Agent** - classifies each claim as `SUPPORTED`, `REFUTED`,
   or `NOT_ENOUGH_EVIDENCE`, with a one-sentence reasoning and source
   citations.
3. **Ethics & Bias Agent** - flags editorial-fairness concerns: reliance on
   a single source, loaded language, or a contested claim being presented
   as settled fact.
4. **Draft Agent** - compiles a markdown report with claim-by-claim verdicts
   and an overall `READY` / `NEEDS EDITOR REVIEW` status.

Every step is written to a structured **audit trail** (JSONL, one entry per
agent action + a run summary) so any verdict a journalist sees can be traced
back to its sources.

See [`docs/architecture.md`](docs/architecture.md) for the full diagram and
design rationale (why TF-IDF over a neural embedder here, why the LLM
backend defaults to a mock, how the audit trail works).

## Why this project

This is a deliberately end-to-end, inspectable system rather than a single
notebook demo, built to demonstrate the specific skills covered in the IBM
RAG and Agentic AI Professional Certificate: retrieval-augmented generation,
vector databases, agent orchestration (here via LangGraph), tool
orchestration via MCP, and multi-agent architectures - applied to a concrete
editorial use case (research, fact-checking, and fairness review) rather
than a generic chatbot.

The Ethics & Bias Agent is the one agent whose design draws directly on a
background in philosophy (M.A., ethics and philosophy of mind): the
underlying judgment calls - what counts as "loaded" language, when a topic
counts as "contested," how much source diversity is "enough" - are
genuinely normative questions, and the module is written so a human editor
can see exactly *why* a flag was raised rather than trusting an opaque bias
score.

## Quickstart

```bash
pip install -r requirements.txt

# run the test suite (offline, mock LLM backend, no API key needed)
pytest -q

# run the fact-check pipeline over the demo eval set and print accuracy
python scripts/evaluate.py

# start the API
uvicorn src.api.main:app --reload
# then: curl -X POST localhost:8000/verify -H "Content-Type: application/json" \
#   -d '{"claims": ["Der EU AI Act verfolgt einen risikobasierten Ansatz."]}'

# run the retriever as a standalone MCP tool server
python -m src.tools.mcp_server
```

By default everything runs against `LLM_BACKEND=mock`, a deterministic
keyword-based fact-checker with zero external dependencies - useful for CI
and for reviewing the code without needing an API key. Set
`LLM_BACKEND=anthropic` (with `ANTHROPIC_API_KEY` set) or
`LLM_BACKEND=openai` (with `OPENAI_API_KEY` set) for production-quality
reasoning; no other code changes are needed, see `src/llm/client.py`.

## Project layout

```
src/
  agents/          research, fact-check, ethics/bias, and draft agents
  orchestration/    LangGraph StateGraph wiring the agents together
  tools/            RAG retriever (Chroma + TF-IDF) + MCP tool server
  llm/              pluggable LLM client (mock / Anthropic / OpenAI)
  audit/            JSONL audit trail + run summary
  api/              FastAPI /verify endpoint
data/
  corpus/           synthetic demo "trusted sources" (not real news - see below)
  eval/             hand-labeled claims (SUPPORTED/REFUTED/NOT_ENOUGH_EVIDENCE)
scripts/
  build_index.py    force a rebuild of the vector index
  evaluate.py       run the pipeline over data/eval/claims.jsonl, report accuracy
tests/              pytest suite (retriever, agents, end-to-end pipeline)
docs/
  architecture.md   diagram + design rationale
```

## A note on the demo data

`data/corpus/*.txt` is **synthetic demo content** written for this project,
not real reporting - it exists purely so the retriever and agents have
something concrete to work with. `data/eval/claims.jsonl` is a small,
hand-labeled evaluation set built to match that corpus. In a real newsroom
deployment, the corpus would be the outlet's own verified source material
(agency wires, official statements, prior reporting), and the eval set would
be a larger, editorially-curated benchmark.

## Current evaluation result

Running `python scripts/evaluate.py` with the default mock backend on the
12-claim demo set:

```
Overall accuracy: 8/12 = 66.7%
```

The retriever finds the correct source for every claim, including the one
with no matching evidence at all (correctly returns `NOT_ENOUGH_EVIDENCE`).
Remaining errors are all cases where a claim contradicts its evidence
*without* a shared negation word (e.g. "cheapest rents" vs. the source's
"highest rents") - a known limitation of the offline keyword-based mock
verifier, not of the retrieval step. See `docs/architecture.md` and
`eval_report.json` for the full breakdown; swapping to `LLM_BACKEND=anthropic`
would resolve these purely semantic contradictions.

## Tech stack

Python, LangGraph, Chroma, FastAPI, MCP (`fastmcp`), pytest.

## Possible extensions

Roughly in order of what would matter most for a real newsroom deployment:

- **Human-in-the-loop review node.** Add a LangGraph edge from
  `ethics_review` back to a `human_review` node whenever
  `needs_editor_attention` is true, pausing the graph (LangGraph supports
  interrupts) until an editor confirms or overrides a verdict, instead of
  just producing a status flag in the report.
- **Semantic (not just lexical) retrieval.** Swap the TF-IDF embedding
  function for a multilingual sentence embedder (e.g.
  `paraphrase-multilingual-MiniLM-L12-v2`) once the corpus grows beyond a
  small demo set, so paraphrased claims that don't share exact terms with
  their source still retrieve correctly.
- **A real fact-checking benchmark.** Replace the 12-claim hand-labeled demo
  set with a proper benchmark (e.g. a German-language subset in the style of
  FEVER) to get a statistically meaningful accuracy number instead of an
  illustrative one.
- **Claim extraction from full article text.** Currently the pipeline takes
  a list of claims as input; a preprocessing agent that extracts checkable
  claims from a full draft article (sentence segmentation + claim
  detection) would let editors paste in a whole draft rather than a
  pre-split list.
- **Source-credibility weighting.** Track a trust/recency score per source
  in the corpus metadata and factor it into both retrieval ranking and the
  fact-check verdict (e.g. downweight or flag single-source claims from a
  low-trust outlet even if lexically well-matched).
- **Multi-language support.** The TF-IDF tokenizer and the mock verifier's
  loaded-language list are currently German-only; both would need
  per-language configuration for a multi-language newsroom.
- **CMS / editorial-tool integration.** Expose `/verify` behind the
  newsroom's existing CMS plugin or editor UI, and push audit-trail entries
  into the newsroom's own logging/observability stack instead of local
  JSONL files.
- **Streaming / incremental verdicts.** For long drafts, stream verdicts
  back to the editor claim-by-claim (LangGraph supports streaming) instead
  of waiting for the full graph to finish before returning a report.
- **Confidence scores.** Have the fact-check agent emit a numeric confidence
  alongside the verdict (straightforward with a real LLM backend via
  logprobs or self-consistency sampling), so the ethics agent and the editor
  UI can distinguish a narrow call from a clear-cut one.
