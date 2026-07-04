# EarningsLens 🔍

**A multi-agent financial intelligence platform that turns raw earnings calls, SEC filings, and market news into cited, auditable research briefs — with a full evaluation harness and production LLMOps.**

> Portfolio project spec for a mid-level SWE (2–6 YOE) pivoting into AI engineering. Designed to be shipped solo in 8–12 weeks and to survive technical interview scrutiny — not a demo, a system.

---

## 1. The Problem (and why this project stands out)

Equity analysts and retail investors drown in unstructured data every quarter: a single earnings season produces thousands of hours of call audio, thousands of 10-Q/10-K/8-K filings, and a firehose of news. Today, synthesizing one company's quarter takes a human analyst hours; doing it across a watchlist is impossible.

**EarningsLens** ingests all three modalities for any US-listed ticker and answers questions like:

- *"What did NVDA's CFO say about data-center margins, and does it match what's in the 10-Q?"*
- *"Summarize guidance changes across my 12-ticker watchlist this quarter, ranked by sentiment shift."*
- *"Which risk factors are new in AAPL's latest 10-K vs. last year's?"*

Every claim in every answer carries a **citation to the exact transcript timestamp or filing paragraph**, because in finance an uncited answer is a liability, not a feature.

Why this beats the usual portfolio fare:

- **It's not a ChatGPT wrapper.** Hybrid retrieval, cross-encoder reranking, multi-agent orchestration with typed state, and an eval harness are the substance — the LLM is one component among many.
- **The data is real, free, and messy.** SEC EDGAR is a genuinely hostile ingestion target (inline XBRL, nested exhibits, inconsistent HTML). Taming it demonstrates real data engineering, which is 60% of the actual AI engineering job.
- **Grounding is measurable.** Financial QA has verifiable ground truth (the numbers are in the filings), so you can build a rigorous faithfulness eval — the thing interviewers ask about most in 2026.

---

## 2. HuggingFace Tasks Integrated

| HF Task | Model (suggested) | Role in the system |
|---|---|---|
| **Automatic Speech Recognition** | `openai/whisper-large-v3` (or `distil-whisper` for cost) | Transcribe earnings call audio with word-level timestamps for citations |
| **Sentence Similarity / Feature Extraction** | `BAAI/bge-m3` or `intfloat/e5-large-v2` | Dense embeddings for the vector index |
| **Text Ranking** | `BAAI/bge-reranker-v2-m3` (cross-encoder) | Rerank top-50 hybrid hits to top-5 before generation — the single highest-ROI RAG upgrade |
| **Text Classification** | `ProsusAI/finbert` | Sentence-level financial sentiment on transcripts and news; powers the sentiment-shift index |
| **Token Classification** | `dslim/bert-base-NER` (fine-tuned on financial text) | Extract tickers, executives, monetary amounts, dates to enrich chunk metadata |
| **Summarization** | Fine-tuned `facebook/bart-large-cnn` or LLM-based | Section-level filing summaries used as parent-document context |
| **Document Question Answering / Table QA** | `google/tapas-large` or LLM + `unstructured` table extraction | Answer numeric questions against XBRL/HTML financial tables |
| **Zero-Shot Classification** | `facebook/bart-large-mnli` | Route incoming news into topic buckets (guidance, litigation, M&A, macro) without labeled data |

Self-hosting 3–4 of these (embeddings, reranker, FinBERT, NER) via **Text Embeddings Inference (TEI)** on a small GPU instance is itself a resume line: *"deployed and load-tested self-hosted inference for 4 HF models."*

---

## 3. Architecture

```mermaid
flowchart TB
    subgraph Ingestion ["Ingestion (Prefect-orchestrated, idempotent)"]
        A[SEC EDGAR API<br/>10-K/10-Q/8-K] --> P[Parser: unstructured.io + XBRL]
        B[Earnings call audio<br/>investor-relations pages / APIs] --> W[Whisper ASR<br/>+ speaker diarization]
        C[News APIs<br/>Finnhub / NewsAPI] --> Z[Zero-shot topic router]
        P & W & Z --> E[Chunker + NER enrichment<br/>+ FinBERT sentiment]
        E --> V[(Postgres + pgvector<br/>dense HNSW + FTS/BM25)]
    end

    subgraph Serving ["Query path (LangGraph)"]
        Q[User query] --> R[Supervisor agent<br/>plans & routes]
        R --> RA[Retrieval agent<br/>hybrid search + RRF + rerank]
        R --> QA2[Quant agent<br/>Table-QA over XBRL facts]
        R --> SA[Sentiment agent<br/>FinBERT aggregates]
        RA & QA2 & SA --> CR[Critic agent<br/>claim-by-claim citation check]
        CR -->|pass| OUT[Cited brief + confidence]
        CR -->|fail| R
    end

    subgraph Ops ["LLMOps"]
        L[Langfuse tracing<br/>cost + latency per node]
        EV[Eval harness: RAGAS + custom<br/>numeric-fidelity checks, CI-gated]
        PR[Prompt registry, versioned]
    end

    V --> RA
    OUT -.-> L
    EV -.->|blocks deploy on regression| Serving
```

### Design decisions worth defending in an interview

1. **Hybrid retrieval, one database.** Postgres with `pgvector` (HNSW) *plus* built-in full-text search, fused with Reciprocal Rank Fusion. Financial queries are keyword-heavy ("Item 1A", "non-GAAP EPS") — dense-only retrieval demonstrably misses them, and your eval harness will prove it with numbers. One Postgres instead of a separate vector DB is a deliberate, defensible simplification (fewer systems, transactional metadata + vectors together); mention Pinecone/Qdrant as the scale-out path.
2. **Parent-document chunking.** Embed small chunks (~300 tokens) for retrieval precision; feed the LLM the enclosing section for context. Store `(ticker, fiscal_period, doc_type, section, timestamp)` metadata and filter *before* vector search.
3. **Supervisor → specialist agents in LangGraph, with typed state.** Retrieval, quantitative (table QA), and sentiment agents run in parallel where the plan allows; a **critic agent** verifies every generated claim against retrieved evidence and forces a retry loop (max 2) on unsupported claims. Bounded loops + checkpointed state = the difference between "agents" and "a prompt that mentions agents."
4. **The critic is cheap insurance.** Claim-level NLI-style verification before the answer leaves the system cuts hallucinated numbers dramatically — and gives you a killer demo moment (show a hallucination getting caught live).

---

## 4. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Orchestration | **LangGraph** | Typed graph state, checkpointing, human-in-the-loop, bounded cycles — the 2026 JD keyword |
| RAG plumbing | **LlamaIndex** (ingestion/chunking) or hand-rolled | Hand-rolling the retrieval layer teaches more; LlamaIndex for parsers |
| Vector + relational | **Postgres 16 + pgvector** | HNSW + FTS + metadata in one box; interview-defensible |
| Reranking / embeddings / classifiers | **HF models on Text Embeddings Inference** | Self-hosted inference story |
| LLM | Claude (primary) with a provider-agnostic gateway (LiteLLM) | Model-swap eval comparisons become a feature |
| Pipelines | **Prefect** (or Dagster) | Scheduled, retryable, idempotent ingestion; backfills |
| Observability | **Langfuse** (self-hosted) | Traces, per-node cost/latency, prompt versions, user feedback capture |
| Evals | **RAGAS + custom pytest harness**, run in CI | Regression-gated deploys — see §5 |
| API / UI | FastAPI + streaming SSE; Next.js or Streamlit front end | Streaming UX with inline citations |
| Infra | Docker Compose → one GPU box (Modal / RunPod) + Fly.io/Railway | Solo-budget friendly |
| Data sources | **SEC EDGAR (free)**, Finnhub (free tier), IR-page audio | Real, live, messy |

---

## 5. The Eval Harness (the part that gets you hired)

Most candidates say "I built RAG." Almost none can answer *"how do you know it works, and how do you know your last change didn't make it worse?"* This is the moat.

**Golden dataset (~150–200 examples), three tiers:**
1. **Retrieval evals** — query → known-relevant chunk IDs. Metrics: recall@k, MRR, nDCG. Built semi-automatically: sample filing sections, have an LLM generate questions answerable *only* from that section, human-verify.
2. **Numeric-fidelity evals** — questions with exact ground-truth answers from XBRL facts ("Q3 FY24 data-center revenue?"). Metric: exact/tolerance match. **This is the differentiator** — most RAG evals are vibes; XBRL gives you deterministic truth.
3. **End-to-end generation evals** — RAGAS faithfulness, answer relevancy, context precision + an LLM-as-judge citation-accuracy score (does each cited chunk actually support the sentence citing it?), spot-checked against your own labels to report judge–human agreement.

**Operationalized:**
- `pytest`-based harness; **CI fails the PR** if faithfulness drops >2 points or retrieval recall@5 drops >3 points vs. baseline.
- Every experiment (chunk size, embedding model, reranker on/off, prompt version) logged as a run; results table lives in the repo (`docs/eval-log.md`) so the improvement narrative is public.
- Langfuse links every production trace to prompt version + git SHA; sampled traces flow back into the golden set.

This directly generates resume material: *"dense-only → hybrid+rerank raised retrieval recall@5 from X→Y"* — real numbers you measured yourself.

---

## 6. 12-Week Solo Roadmap

| Weeks | Milestone | Cut line |
|---|---|---|
| 1–2 | EDGAR ingestion for 5 tickers → parsed, chunked, embedded in pgvector; basic FastAPI RAG answering with citations | Ship even if chunking is naive |
| 3–4 | Hybrid search + RRF + cross-encoder reranker; **v1 golden dataset (50 ex) + retrieval eval in CI** | Evals before agents, always |
| 5–6 | Whisper transcript pipeline with timestamps; FinBERT + NER enrichment; timestamp-cited answers | Use pre-recorded calls; skip diarization if behind |
| 7–8 | LangGraph: supervisor + retrieval/quant/sentiment agents + critic loop; Langfuse tracing end to end | Quant agent can start LLM-only, TAPAS later |
| 9–10 | Full eval harness (numeric-fidelity + RAGAS + judge), regression gates, eval-log doc; scale to 25–50 tickers | 25 tickers is plenty |
| 11–12 | Streaming UI with inline citations + watchlist digest; load test (Locust); README architecture writeup + demo video | The writeup *is* the portfolio |

**Scope discipline:** ship weeks 1–4 as a complete, honest RAG system first. Agents and audio are additive layers, not prerequisites.

---

## 7. Mapping to Real 2026 AI-Engineering JDs

| JD requirement (verbatim from real postings) | Where EarningsLens proves it |
|---|---|
| "Design and deploy RAG pipelines" | Hybrid retrieval, RRF, reranking, parent-document strategy, metadata filtering |
| "Multi-agent frameworks (LangGraph, AutoGen)" | Supervisor/specialist/critic graph with typed state, checkpoints, bounded retries |
| "LLM evaluation and benchmarking" | 3-tier golden dataset, RAGAS + deterministic numeric evals, judge/human agreement, CI gates |
| "LLMOps / observability" | Langfuse traces, cost-per-query tracking, prompt registry, regression-gated deploys |
| "Fine-tune and deploy open-source models" | Self-hosted TEI serving; optional LoRA fine-tune of FinBERT on earnings-call sentences |
| "Data pipelines for unstructured data" | EDGAR/XBRL parsing, ASR pipeline, Prefect orchestration, idempotent backfills |
| "Cost/latency optimization" | Model-tiering (distil-whisper, small-vs-large embedding ablation), prompt caching, semantic caching layer |

---

## 8. Resume-Ready Impact Bullets (templates — fill with *your measured* numbers)

- Built a multi-agent financial-research platform (LangGraph, Claude, pgvector) ingesting **N** SEC filings and **M** hours of earnings-call audio across **T** tickers, serving cited answers at **p95 < X s**.
- Improved retrieval recall@5 from **X% → Y%** by replacing dense-only search with hybrid BM25+vector fusion and cross-encoder reranking, validated on a 200-example golden dataset.
- Cut hallucinated numeric claims by **Z%** with a critic-agent verification loop benchmarked against deterministic XBRL ground truth.
- Reduced cost per query **~W%** via model tiering, prompt caching, and semantic caching, tracked per-request in Langfuse.
- Built a CI-gated eval harness (RAGAS + custom numeric-fidelity suite) that blocks deploys on faithfulness regressions.

Honest, self-measured numbers on a public repo beat inflated employer numbers in interviews — you can defend every one to arbitrary depth.

## 9. Portfolio Presentation

- **README with the architecture diagram and a "design decisions" section** — interviewers read this before your code.
- **`docs/eval-log.md`** showing the experiment history: what you tried, the numbers, what you kept. This is the single most differentiating artifact.
- **3-minute demo video**: watchlist question → streamed cited answer → click a citation → *show the critic catching a hallucination*.
- **A blog post** ("What building a citation-faithful RAG system taught me about eval-driven development") — recruiters index on these.

---

## Appendix: Two Alternate Concepts (same skills, different domain)

1. **ClauseGuard** — contract-intelligence copilot: Document QA + Visual Document Retrieval (ColPali) + Token Classification over CUAD (free labeled contract dataset); agents for clause extraction, risk scoring, precedent retrieval. Pick if you prefer legal-tech and want a vision-retrieval angle.
2. **TriageOps** — production-incident copilot: RAG over your own runbooks/GitHub issues + log summarization + zero-shot alert classification; agents that propose diagnoses with cited runbook steps. Pick if you want maximum resonance with SWE-background interviewers.

Both reuse the identical spine — hybrid RAG, LangGraph agents, eval harness, Langfuse — so the roadmap above transfers directly.
