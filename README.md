# Agentic RAG with an Observe/Verify Loop

**An AI agent is not a smarter prompt. It's a loop.**

Most RAG demos retrieve once and generate — trusting whatever came back.
This project builds the step everyone skips: **OBSERVE**. After every
retrieval round, the agent verifies coverage and evidence strength, and
replans with targeted queries when something is missing, instead of
answering confidently from incomplete evidence.

By **Sree Udhai Raj**, AI/ML Engineer — a portfolio project on agentic
retrieval, document intelligence, and evaluation-first design.

## Architecture

```mermaid
flowchart LR
    G[Goal] --> P[Plan<br/>sub-queries + required sections]
    P --> R[Retrieve<br/>TF-IDF / embeddings]
    R --> O{Observe<br/>coverage + evidence check}
    O -- gaps found --> RP[Replan<br/>targeted queries]
    RP --> R
    O -- verified --> A[Answer<br/>with citations]
    A --> V[Citation verification<br/>strip unverifiable cites]
```

## How it works

1. **Plan** — the question is decomposed into sub-queries, and the
   document sections a complete answer needs are named up front
   (e.g. a question about debt requires the *Liquidity and Debt* section).
2. **Retrieve** — chunks are pulled per sub-query. The bundled retriever
   is pure-Python TF-IDF (stdlib only, fully offline); swap in embeddings
   behind the same interface.
3. **Observe** — three checks before any generation:
   - *Coverage*: are all required sections actually in the retrieved set?
   - *Evidence*: does the retrieved text share enough vocabulary with the
     question to plausibly answer it?
   - *Citations*: does every citation in the final answer point at a real
     retrieved chunk? Fabricated citations are stripped and reported.
4. **Replan** — missing sections become targeted follow-up queries
   ("Liquidity and Debt details figures") and the loop repeats, up to a
   round cap.
5. **Answer** — extractive with citations by default (offline); set
   `OPENAI_API_KEY` to generate with an LLM instead. The verify loop runs
   identically either way.

## Quickstart

No dependencies for the demo — Python 3.10+ standard library only.

```bash
git clone <this-repo>
cd agentic-rag-observe-loop
python demo.py
python demo.py "What are the main risk factors and revenue growth drivers?"
```

Optional LLM generation (OpenAI or any OpenAI-compatible endpoint,
including Azure OpenAI):

```bash
export OPENAI_API_KEY=...
export OPENAI_MODEL=gpt-4o-mini          # optional
export OPENAI_BASE_URL=https://.../v1    # optional, for Azure/compatible APIs
python demo.py
```

## Example output

```
Q: Summarize the revenue growth, main risk factors, and debt position. What is the outlook?

--- agent trace ---
[   goal] Summarize the revenue growth, main risk factors, and debt position. What is the outlook?
[   plan] 5 sub-queries; required sections: Liquidity and Debt, Outlook, Revenue, Risk Factors
[observe] round 1: 7 chunks, evidence 40%; coverage OK
[ verify] all 3 citations verified

--- answer (rounds: 1, verified: True) ---
Based on the retrieved evidence:
- Total revenue grew 18 percent year over year, driven by subscription
  growth in financial services accounts. [acme_cloud_10k.md#revenue:0]
- Commercial real estate concentration remains the principal credit risk,
  particularly office properties in secondary markets.
  [northwind_bank_annual.md#risk-factors:0]
- Management expects subscription growth to continue, with full-year
  revenue guidance raised at the third-quarter update.
  [acme_cloud_10k.md#outlook:0]
```

Sample documents in `sample_docs/` are synthetic (fictional companies),
structured like financial filings with section headings.

## Tests

```bash
pip install pytest
python -m pytest tests/ -q
```

12 tests covering the observe/verify logic (citation fabrication,
missing-section detection, evidence scoring) and the full agent loop.

## Project layout

```
agentic_rag/
  agent.py       # the loop: plan -> retrieve -> observe -> replan -> answer
  verify.py      # OBSERVE step: coverage, evidence, citation checks
  retrieval.py   # pure-Python TF-IDF retriever (offline fallback)
  documents.py   # section-aware loading + chunking with citation ids
  llm.py         # optional LLM generation; extractive answer by default
demo.py          # CLI demo against sample_docs/
sample_docs/     # synthetic filing-style documents
tests/           # pytest suite
```

## Design notes

- **Verify before generate.** Retrieval quality is checked with cheap,
  deterministic signals before any model call — the same instinct behind
  RAG evaluation harnesses (faithfulness, context recall), applied inside
  the loop instead of after it.
- **Citations are claims.** An answer that cites a chunk that was never
  retrieved is hallucinating its provenance; those citations are removed,
  not shipped.
- **Offline-first.** The whole loop runs with zero API keys so anyone can
  clone and run it; LLM generation is an upgrade, not a requirement.
