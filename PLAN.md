# Agentic Multimodal RAG: Implementation Plan

Status: approved; Phases 0-4 done, Phase 5 in review (dev-set run pending quota). Based on `project-idea.txt`, which is
unchanged.

## 1. Goal

Ask questions across PDF, DOCX, XLSX and image documents, and get answers whose
citations are checked, or an explicit "not enough evidence". Quality is measured
on a benchmark from the first retrieval phase onward.

## 2. Changes from the original idea

| Original | Change | Why |
|---|---|---|
| OpenSearch + Qdrant | Qdrant only, with dense and BM25 sparse vectors | Hybrid search and RRF in one store; OpenSearch needs too much RAM here |
| PostgreSQL | SQLite in dev, PostgreSQL in deployment, both via SQLAlchemy | No server needed locally |
| MinIO | Local folder behind a `BlobStore` interface; S3 later | Same design, no extra service |
| Celery + Redis | Job table in the database + one worker process | Durable and retryable; enough for one machine |
| 9 agents | 4 LLM steps (plan, research, answer, verify); the rest are tools | Retrieval, fusion and SQL are deterministic; fewer LLM calls means less cost, latency and error |
| Separate Planner and Router | One planner with schema-validated output | Routing is a field in the plan |
| Tables as embedded text | Embeddings find the table; read-only SQL over stored table cells computes the answer | LLM arithmetic over table text is unreliable |
| Docling for everything | PyMuPDF, python-docx and openpyxl; vision model for scanned pages | Docling needs PyTorch, too heavy for this RAM |
| LangChain + LangGraph | LangGraph + a thin provider interface | Fewer abstractions to debug |
| Evaluation in week 7 | Starts in Phase 2 | Otherwise retrieval choices are guesses |
| Access control in week 8 | In the schema and search filter from Phase 1 | Costly and risky to retrofit |
| 200-300 questions up front | 40 first, then about 120 | Reviewed questions matter more than volume |
| RAGAS as the main metric | Custom deterministic metrics first, LLM judge second | Recall and citation checks need no judge |
| Langfuse, Prometheus, Grafana | Trace table + UI view; OpenTelemetry export later | Too heavy locally |
| Fixed 8-week roadmap | Phases with exit checks | Progress is tied to working results |

Deferred until the MVP is benchmarked: audio/video, PPTX, Neo4j, long-term memory,
React, AWS, Grafana.

## 3. Architecture

```
Upload -> blob store + job row -> worker: parse -> chunk -> caption -> embed -> Qdrant + SQL DB

Query -> plan -> retrieve (text | image | table tools, run per subtask)
              -> research (enough evidence? if not, rewrite and retry, max 2)
              -> answer (structured claims, each with evidence IDs)
              -> verify -> final answer | partial answer | abstain
```

Rules:
- Every evidence item has a stable ID, document version, page or cell range, and raw text.
- User and department filters are applied inside each search and table query, never by the LLM.
- Verification runs code checks first (cited ID exists, quote is on the page, numbers match
  SQL output), then an LLM support check on each claim.
- Each query has limits on LLM calls, retries, tokens and time.
- Document text is treated as untrusted data. Table SQL is read-only, single-statement,
  limited to permitted tables, with external file access disabled.

## 4. Stack

Python 3.11 with uv, FastAPI, LangGraph, Pydantic, SQLAlchemy (SQLite), Qdrant, PyMuPDF,
python-docx, openpyxl, Streamlit, pytest.

Local models run on the CPU as ONNX through fastembed. PyTorch was dropped: this laptop
has too little free RAM for it.
- Text embeddings: `BAAI/bge-small-en-v1.5` (384 dimensions).
- Keyword search: `Qdrant/bm25` sparse vectors, fused with dense results by RRF in Qdrant.
- Reranker: `Xenova/ms-marco-MiniLM-L-6-v2`, on the top 20 candidates.
- Images: CLIP ViT-B/32, image and text encoders, for text-to-image search.
- Reasoning and vision: free cloud APIs behind `LLMProvider`, with caching, quota tracking
  and fallback across Google, Groq and OpenRouter.

Qdrant runs as the native Windows server (`data/qdrant-server/qdrant.exe`).

Docling is dropped for now: it depends on PyTorch. PyMuPDF covers text-based PDFs; scanned
pages, if any, are sent to the vision model.

### Phase 0 measurements (21 Dec 2026, CPU, 2 threads, 0.4–1.2 GB RAM free)

| Model | Peak RAM | Speed | Quality check |
|---|---|---|---|
| bm25 | 79 MB | 4,571 passages/s | pass |
| bge-small | 228 MB | 3.3 passages/s | pass |
| nomic-text (quantized) | 477 MB | 1.0 passages/s | pass |
| bge-base | 631 MB | 1.2 passages/s | pass |
| MiniLM reranker | 231 MB | 5.0 pairs/s | pass |
| Jina turbo reranker | 324 MB | 3.8 pairs/s | pass |
| bge-reranker-v2-m3 int8 | not run | not run | too little RAM free |
| nomic-vision (quantized) | 400 MB | 1.2 images/s | pass |
| CLIP ViT-B/32 vision | 474 MB | 4.3 images/s | pass |

Test passages were about 200 tokens each. The speeds are probably held back by memory
pressure, so they are a lower bound.

| Qdrant mode | Insert 2,000 points | Filtered hybrid query |
|---|---|---|
| Embedded | 26.8 s | 98 ms |
| Windows server | 2.3 s | 22 ms (59 MB RAM) |

## 5. Phases and tasks

Work stops for your review at the end of every phase.

### Phase 0: Setup and feasibility
- [x] 0.1 Git repo, uv project, settings, lint, pytest, `.env.example`
- [x] 0.2 Measure RAM and speed for embeddings, rerankers and image models
- [x] 0.3 Choose Qdrant mode and final models from those results
- [x] 0.4 `LLMProvider` with structured output, fallback, quotas, caching, call log and a fake
- [x] 0.5 Public corpus in `data/corpus`: Microsoft annual reports FY2024 and FY2025
  (DOCX + XLSX), NIST CSF 1.1 and 2.0, NIST SP 800-207 (PDF)
- [x] 0.6 Working keys for a second provider (Groq answered in Phase 3)

Exit: every chosen model runs on this machine; measurements recorded.

### Phase 1: Ingestion (done 21 Dec 2026)
- [x] 1.1 Schema: users, departments, documents, versions, chunks, tables, cells, images, jobs
- [x] 1.2 Blob store, content hashing, skip unchanged files, version linking
- [x] 1.3 PDF and DOCX parsers with headings, pages and tables; vision fallback for scanned pages
- [x] 1.4 XLSX parser; every table (Excel, Word, PDF) stored as labelled cells in SQLite
- [x] 1.5 Image extraction and vector-figure rendering; captions from the vision model,
  with logos marked decorative
- [x] 1.6 Section-aware chunking with document, date and heading context
- [x] 1.7 Worker with job status, retries, back-off and failure reasons

Exit: met. The corpus ingests in about 2 minutes without captions; re-running changes nothing.
Hand review files: `uv run python -m scripts.inspect_doc "<document>"` writes `data/review/`.

| Document | Chunks | Tables | Images (captioned) |
|---|---|---|---|
| Microsoft Annual Report 2024 | 401 | 75 | 3 (3) |
| Microsoft Annual Report 2025 | 347 | 68 | 3 (3) |
| Microsoft Financial Statements FY24, FY25 | 43 each | 12 each | 0 |
| NIST CSF v1.1 (version 1) | 128 | 6 | 3 (3) |
| NIST CSF v2.0 (version 2, current) | 71 | 2 | 9 (7) |
| NIST SP 800-207 | 177 | 6 | 12 (12) |

Changes from the original Phase 1 plan:
- SQLite instead of DuckDB for tables, because DuckDB allows only one process to open a
  file while another writes to it. Phase 2 queries run on a read-only connection limited
  to SELECT on the cells.
- Headings come from the PDF outline, font size or bold text (Word reports here use no
  heading styles).
- Contextual chunk prefixes are built from metadata, not written by an LLM, to save free quota.

Known limits: Word files have no page numbers, so their citations use section names. 47
text chunks are one-line notes such as "Refer to accompanying notes."

### Phase 2: Retrieval and benchmark
- [x] 2.1 Dense + BM25 indexing with permission and version filters
- [x] 2.2 RRF fusion and reranking
- [x] 2.3 Image search by CLIP and caption
- [x] 2.4 Table search and guarded read-only SQL over table cells
- [x] 2.5 First 40 questions with known sources, drafted by Claude (your review pending)
- [x] 2.6 Recall@K, MRR and NDCG runner, comparing dense, BM25, hybrid and reranked
- [x] 2.7 Permission leak tests

Exit: comparison table produced; text Recall@5 target 85%; zero permission leaks.

Result (21 Dec 2026): met with hybrid search. Full report: `eval/results/retrieval.md`
(`uv run python -m scripts.eval_retrieval`).

| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency |
|---|---|---|---|---|---|
| dense | 76.2% | 81.2% | 0.620 | 0.594 | 53 ms |
| bm25 | 91.2% | 93.8% | 0.701 | 0.671 | 9 ms |
| hybrid (default) | 90.0% | 91.2% | 0.735 | 0.687 | 48 ms |
| hybrid + MiniLM rerank | 81.2% | 91.2% | 0.647 | 0.667 | 4,062 ms |

Permission leak check: 0 leaks (finance and security users, current and old versions,
text, table and image search). Index: 1,210 chunks and 28 images, built in about 8 minutes.

Findings:
- The MiniLM reranker lowers quality and adds 4 s per query, so hybrid is the default.
  The reranker stays available as a mode.
- Dense search alone is weak on numbers and table rows; BM25 carries those.
- Comparison questions need both sides in the top 5 and fail most often. Phase 3 runs one
  search per side, which should fix this.
- Parser defects found: the "Return of Cash to Shareholders" sheet files its quarterly
  block under FY25 columns, and "Segment Revenue & OI" gives operating income rows the
  same labels as revenue rows.

Changes from the original Phase 2 plan:
- CLIP instead of SigLIP, as measured in Phase 0.
- Table SQL runs over a temporary copy of the permitted cells; the authorizer allows reads
  of that copy only.

### Phase 3: Agent workflow
- [x] 3.1 Graph state, plan schema with dependencies, limits
- [x] 3.2 Retrieval tools returning structured evidence
- [x] 3.3 Research step with bounded corrective retrieval and multi-hop
- [x] 3.4 Answer step with claim-level citations
- [x] 3.5 Verification: citations, numbers, dates, contradictions, abstention
- [x] 3.6 Execution trace: steps, latency, tokens, cost
- [x] 3.7 Plain-RAG baseline for comparison

Exit: comparison, calculation, diagram and unanswerable questions work end to end.

Result (21 Dec 2026): met. 13 end-to-end questions with real cloud models
(`uv run python -m scripts.eval_agent`, report in `eval/results/agent.md`):

| Mode | Passed | Citation accuracy | Unsupported claims shown | LLM calls | Tokens | p50 latency |
|---|---|---|---|---|---|---|
| agent | 11/13 (12/13 in the previous run) | 95.7% | 0 | 3.1 | about 6,000-8,000 | 7-12 s |
| plain RAG | 10/13 | 94.7% | 1 | 1 | about 2,300-2,800 | about 2 s |

Tokens and latency are from the first, uncached runs; rate-limit waits on the free tiers
caused some single questions to take 30-95 s. Cost is $0 (free tiers). The pass count
moves by one between runs because the answer model's wording varies (a06: one run states
the EPS difference of $1.84, the next only both EPS values).

Final run by type: comparison 2/3, calculation 2/3, diagram 2/2, version 1/1, lookup 1/1,
unanswerable 2/2, permission 1/1 (no evidence from the other department's document).

How it works (`app/agent/`):
- LangGraph: plan -> question search -> research, one step per node visit -> answer ->
  one corrective round if the answer is incomplete -> answer -> verify.
- The plan is schema-checked (at most 4 steps, dependencies only on earlier steps,
  document names checked against what the user may read).
- Tools: text (hybrid search), table (the LLM writes SQL over permitted cells, one repair,
  may decline), image (CLIP + captions). Permissions come from SQL, never from the LLM.
- Code checks on every claim: cited ids exist, numbers and years appear in the cited
  evidence (allowing units, rounding and one step of arithmetic), quotes found. Then one
  LLM check per answer: support per claim, contradictions, and whether the answer
  addresses the question. Failing claims are dropped; no claim left means abstain.
- Limits per question: 8 LLM calls, 240 s, 2 retrieval retries per step. If the model
  fails, the plan falls back to one search and the answer abstains.

Findings:
- The remaining failure (a03, U.S. headcount 2024 vs 2025) is the answer model: the
  corrective round retrieves both paragraphs, but flash-lite reads only one; the verifier
  then judges the answer incomplete and the agent abstains instead of half-answering.
- The agent caught that the FY25 report restates FY24 Microsoft Cloud revenue ($137.7
  billion, new definition) against $137.4 billion in the FY24 report.
- Early runs showed the planner renaming metrics and over-restricting documents; fixed by
  prompt rules, a plain search on the whole question, and treating document filters as
  hints.
- One baseline run gave FY24 diluted EPS as $11.82 (the table says 11.80) and the number
  check accepted it, because it allowed 0.6% either way. The check now holds a number to
  the precision it is written in: "11.82" must match within 0.005, "15%" within 0.5.

Changes from the original Phase 3 plan:
- Corrective retrieval runs without an extra LLM call: it reuses the planner's
  rephrasings, each step's goal and the gap the answer reported.
- Groq (gpt-oss-120b) works now; its 8,000 tokens/minute limit sends long answer prompts
  to Gemini flash-lite.

### Phase 4: API and UI
- [x] 4.1 FastAPI: upload, status, search, query with streaming, conversations, feedback
- [x] 4.2 Login and basic roles; rate limits
- [x] 4.3 Conversation memory for follow-up questions
- [x] 4.4 Streamlit: Knowledge Base, Assistant, Agent Trace, Evaluation

Exit: full demo from upload to cited answer in the browser.

Result (21 Dec 2026): met. Checked live as fiona (finance): a Word file uploaded through
the API was parsed and indexed by the worker within seconds and answered with a citation; a
follow-up ("And in fiscal year 2024?") was rewritten and answered; a question about the
security department's framework abstained with no evidence from it; adding a version to
that document was refused. All four UI pages render against the live API.

Run it:
```
uv run python -m scripts.users set-password --generate --all   # writes data/demo-passwords.txt
uv run uvicorn app.api.main:app --port 8000                     # API + background worker
uv run streamlit run ui/app.py                                   # UI on http://localhost:8501
```

How it works:
- API (`app/api/main.py`): every request resolves the user's scope from the database.
  Members upload only to their own department and cannot add versions to other
  departments' or public documents; admins manage users. Files up to 50 MB.
- Passwords are hashed with scrypt; login tokens are random and stored as SHA-256 hashes,
  expire after 12 hours and end when the password changes.
- Rate limits per user: 10 questions/min, 60 searches/min, 20 uploads/hour, 10 login
  attempts per name per 5 minutes.
- `/query/stream` sends each agent step as a server-sent event, then the result. Each
  answer is stored with its full trace; users rate answers (thumbs up or down).
- Follow-ups: a "rewrite follow-up" step turns the question into a standalone one from the
  last 3 turns (one LLM call, only when there is history).
- The API runs the ingestion worker in a thread and shares its models with search, so
  the models are loaded once.

Known limits:
- Rate limits live in memory, so they hold for one API process only.
- Document names are unique across departments, so a refused upload reveals that a
  document of that name exists.
- The baseline does not use conversation history.

### Phase 5: Evaluation and hardening
- [x] 5.1 Benchmark grown to 139 questions (99 dev, 40 held out, stratified by kind), drafted by Claude (your review pending)
- [x] 5.2 Faithfulness, citation accuracy, abstention, routing, latency and cost (held-out 40/40; dev set not yet run)
- [x] 5.3 Agentic vs plain RAG comparison
- [x] 5.4 Prompt injection and failure tests; caching keyed by permissions (real-model injection run: 6/6)
- [x] 5.5 Dockerfile and Compose, CI, README, GUIDE.md, run.py launcher

Exit: measured report. Targets: citation accuracy 95%, faithfulness 90%.

Progress (21 Dec 2026):
- Retrieval on 121 labelled questions: hybrid Recall@5 81.8% (90.0% on the first 40),
  BM25 83.9%, 0 permission leaks. Text 98%, figures 100%, tables 85%; comparison and
  calculation about 50%, since one search must find both sides (the agent searches each).
- Held-out end to end, 40 questions (exit targets met):

  | Mode | Correct | Citation acc. | Faithfulness | Refusals ok | False refusals | Leaks | LLM calls | p50 |
  |---|---|---|---|---|---|---|---|---|
  | agent | 35/40 | 100% (51) | 98.0% | 7/8 | 3/32 | 0 | 3.0 | 10.9 s |
  | baseline | 33/40 | 100% (50) | 100% | 7/8 | 3/32 | 0 | 1.0 | 4.0 s |

  The agent wins on version (3/4 vs 0/4) and figure questions (4/4 vs 3/4); the baseline
  wins on plain text lookups (10/10 vs 8/10; agent false refusals on n12, planner said
  out of scope, and n14). Label flaws to review: c06 expects "18%", but the agent's
  17.6% / 18.2% from the tax table is right; u04 expects a refusal, but "CSF does not
  set password rules" is a correct answer. Scores are raw; labels unchanged.
- Prompt injection with real models: 6/6 passed; in the forged-tag case one claim was
  dropped by the code checks.
- Quota: Groq hit its 100/day limit, Gemini flash-lite returned HTTP 503 (overloaded) for
  long stretches. The runner saves each row and resumes; a retry loop resumes every 20 min.

Hardening done:
- Search backend down: API returns 503 with Retry-After, no internals; stream sends a
  generic error event.
- Damaged uploads (bad PDF, DOCX or XLSX) fail at once with a clear message instead of
  being retried three times.
- Model fallbacks are logged with their reason.
- Injection tests (unit): an obeyed planted instruction is dropped by the code checks;
  planted text reaches the model only inside evidence tags; cache keys differ per scope.
  Found limit: numbers a document itself states in digits pass the number check.
- `scripts/eval_injection.py`: 6 real-model cases (fact override, forged evidence tag,
  prompt extraction, link exfiltration, cross-department, user override).
- `ingest_corpus` downloads missing corpus files from their public URLs and checks SHA-256.
- Docker image (one image, API or UI), Compose with Qdrant, GitHub Actions CI (ruff,
  pytest, docker build). Docker is not installed here, so the image is untested until CI runs.
- Tests: 124 passing.

### Phase 6: Optional extensions
Audio/video, PPTX, PostgreSQL + S3 cloud deployment, React, knowledge graph. Chosen
from benchmark gaps and your interests.

## 6. Risks

| Risk | Response |
|---|---|
| Low RAM or VRAM | Phase 0 measurements, fallback models, small batches, models unloaded between stages |
| No Docker locally | Run natively; validate containers in CI or on another machine |
| API cost | Logged per query, captions cached, hard limits per query |
| Confidential data sent to a cloud model | Public or synthetic documents only |
| Benchmark bias | You review questions; held-out set is not used for tuning |

## 7. Decisions needed

1. LLM provider (recommended: cloud API)
2. UI (recommended: Streamlit)
3. Corpus (recommended: public annual reports for two years plus two versions of a technical manual)
