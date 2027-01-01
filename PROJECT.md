# Project Overview: Agentic Multimodal RAG with Verified Citations

This document describes the whole project in one place: what it does, how it is built,
what technology it uses and why, how each part of the code works, how quality is measured,
and how to run it.

For a short summary and the results, see [README.md](README.md). For step-by-step use of
the app, see [GUIDE.md](GUIDE.md). For the original plan and its phases, see
[PLAN.md](PLAN.md).

---

## Contents

1. [What it does](#1-what-it-does)
2. [Architecture at a glance](#2-architecture-at-a-glance)
3. [Technology used, and why](#3-technology-used-and-why)
4. [How a document becomes searchable](#4-how-a-document-becomes-searchable)
5. [How a question is answered](#5-how-a-question-is-answered)
6. [Routing: greetings, documents, general knowledge, web](#6-routing-greetings-documents-general-knowledge-web)
7. [Voice questions](#7-voice-questions)
8. [Security](#8-security)
9. [Data model and storage](#9-data-model-and-storage)
10. [API and user interface](#10-api-and-user-interface)
11. [Code map: every module](#11-code-map-every-module)
12. [How it was built: phases and decisions](#12-how-it-was-built-phases-and-decisions)
13. [Measuring quality](#13-measuring-quality)
14. [Tests and CI](#14-tests-and-ci)
15. [Running it](#15-running-it)
16. [Configuration](#16-configuration)
17. [Known limits](#17-known-limits)

---

## 1. What it does

An enterprise knowledge assistant. You upload documents, ask questions in plain English
(typed or spoken), and get answers in which every statement cites its source. Before an
answer is shown, code checks each citation. When the evidence is not good enough, the
system says so instead of guessing.

| Capability | Details |
|---|---|
| **Document types** | PDF, Word (DOCX), Excel (XLSX), PowerPoint (PPTX), and web pages added by address |
| **Multimodal** | Tables are stored cell by cell for exact calculations. A vision model describes figures, using the text around each one, so a figure can be found by searching. PowerPoint charts are read from their stored data, so their numbers are exact |
| **Hybrid search** | Meaning (dense vectors) plus exact words (BM25), fused with reciprocal rank fusion. CLIP handles text-to-image search |
| **Agent** | Plans the question, searches step by step (text, table SQL or image), answers with structured claims, and runs one extra round of searches if something is missing |
| **Verified citations** | Every claim must cite real evidence, and every number and year in it must appear in that evidence. Then an LLM judges whether each claim is supported. Claims that fail are dropped |
| **Permissions** | Each user sees only their department's documents. This is enforced in code, inside every search, never by the LLM |
| **Version history** | Each upload of a document with the same name becomes a new version. Old versions stay searchable for questions about what changed. Each version's edition ("CSF 1.1") is read from its text, so a question that names an old edition searches that version |
| **Routing** | Greetings get a friendly reply. Document questions go to RAG. Settled facts come from the model's general knowledge, and current facts from a web search (Tavily) |
| **Voice** | Speak a question. Whisper Large v3 transcribes it, guided by the names of your documents |
| **Conversations** | Follow-up questions such as "and in 2024?" are rewritten using the previous turns |
| **Caching** | A repeated question gets its saved, verified answer back with no LLM call and no search; web results are reused for an hour |
| **Transparency** | Each answer comes with a step-by-step trace: plan, searches, LLM calls, tokens, latency and which checks passed |

It runs on a **6 GB Windows laptop; a GPU is optional**. Local ONNX models do the search
(indexing uses the GPU when there is one), and free-tier cloud LLMs do the reasoning.

---

## 2. Architecture at a glance

```mermaid
flowchart LR
    subgraph Client
        UI[Streamlit UI<br/>:8501]
    end
    subgraph Server["FastAPI process :8000"]
        API[API<br/>auth, rate limits,<br/>uploads, SSE]
        W[Ingestion worker<br/>background thread]
        AG[LangGraph agent]
        BL[Plain RAG baseline]
    end
    subgraph Local["Local, on CPU"]
        EMB[fastembed ONNX<br/>bge-small, BM25, CLIP]
        Q[(Qdrant<br/>:6333)]
        DB[(SQLite<br/>app.sqlite)]
        BLOB[(Blob store<br/>data/blobs)]
    end
    subgraph Cloud["Free-tier cloud"]
        LLM[Google Gemini<br/>Groq<br/>OpenRouter]
        STT[Groq Whisper]
        WEB[Tavily search]
    end
    UI -->|HTTP + token| API
    API --> W
    API --> AG
    API --> BL
    W --> BLOB
    W --> EMB
    W --> Q
    W --> DB
    W -->|captions| LLM
    AG --> EMB
    AG --> Q
    AG --> DB
    AG --> LLM
    AG --> WEB
    API --> STT
```

Two flows run through it:

```
Upload   -> blob store + job row -> worker: parse -> chunk -> caption -> embed -> Qdrant + SQLite

Question -> small talk? -> rewrite follow-up -> plan -> search per step (text | table SQL | image)
         -> answer (claims + evidence ids) -> [one corrective search round]
         -> verify (code checks, then LLM judge) -> answer | partial | abstain
         -> [if abstained and allowed: general knowledge -> web search]
```

---

## 3. Technology used, and why

### Core stack

| Layer | Technology | Why this choice |
|---|---|---|
| Language | Python 3.11, managed with **uv** | Fast, reproducible installs from `uv.lock` |
| API | **FastAPI** + Uvicorn | Typed request bodies, automatic docs at `/docs`, server-sent events for streaming |
| UI | **Streamlit** 1.68 | A full multi-page UI in Python, with built-in audio recording in the chat box |
| Agent | **LangGraph** | An explicit state machine: each step is a node, and the routing between them is code |
| Validation | **Pydantic** v2 | Every LLM output (plan, answer, verdict) is checked against a schema |
| Database | **SQLite** via **SQLAlchemy** 2 | Documents, versions, chunks, table cells, jobs, users and conversations, with no server to run. The same code works with PostgreSQL |
| Vector store | **Qdrant** 1.20 (native server) | Dense and sparse vectors plus RRF fusion in one store, with payload filters for permissions |
| Local models | **fastembed** (ONNX on CPU) | No PyTorch, so it fits in the RAM of a 6 GB laptop |
| Parsers | PyMuPDF, python-docx, openpyxl, python-pptx, lxml | Light, pure-Python or C libraries; no LibreOffice or Docling needed |
| HTTP | httpx | Web page fetching, Tavily and the UI client |
| LLM access | openai SDK (OpenAI-compatible endpoints) | One client for Google, Groq and OpenRouter |
| Lint and format | ruff | One fast tool for both |
| Tests | pytest | 247 tests, with no API keys or network |
| Packaging | Docker + docker compose, GitHub Actions | Three containers; CI runs lint, tests and a Docker build |

### Models

| Job | Model | Runs |
|---|---|---|
| Text embeddings | `BAAI/bge-small-en-v1.5` (384 dimensions) | Local, ONNX |
| Keyword search | `Qdrant/bm25` sparse vectors | Local |
| Image search | CLIP ViT-B/32 (image and text encoders) | Local, ONNX |
| Reranker (off by default) | `Xenova/ms-marco-MiniLM-L-6-v2` | Local, ONNX |
| Reasoning (plan, answer, verify) | Gemini 3.1 Flash-Lite, then GPT-OSS-120B on Groq, then fallbacks | Cloud, free tier |
| Figure captions and scanned pages | Gemini 3.1 Flash-Lite, then vision fallbacks | Cloud, free tier |
| Evaluation judge | GPT-OSS-120B on Groq first, so a different model judges the answers | Cloud, free tier |
| Speech to text | Whisper Large v3, then Large v3 Turbo (Groq), then Gemini | Cloud, free tier |
| Web search | Tavily Search API (1,000 searches a month free) | Cloud |

The local models were chosen by measurement. Phase 0 benchmarked each candidate for peak
RAM and speed on this laptop (see [PLAN.md](PLAN.md#phase-0-measurements-21-dec-2026-cpu-2-threads-0412-gb-ram-free)).
bge-small used 228 MB, against 631 MB for bge-base. The Qdrant server inserted 2,000
points in 2.3 s, against 26.8 s in embedded mode.

---

## 4. How a document becomes searchable

```mermaid
flowchart LR
    A[Upload file<br/>or add URL] --> B{Same content<br/>as before?}
    B -->|yes| X[Skip]
    B -->|no| C[Blob store<br/>by SHA-256]
    C --> D[Job row<br/>queued]
    D --> E[Worker: parse]
    E --> F[Chunk<br/>≤350 tokens,<br/>never crosses a heading]
    E --> G[Tables<br/>cell by cell]
    E --> H[Images]
    H --> I[Caption with<br/>vision model + context]
    F --> J[Embed:<br/>dense + BM25]
    I --> J
    H --> K[Embed: CLIP]
    J --> L[(Qdrant)]
    K --> L
    G --> M[(SQLite)]
    F --> M
```

1. **Accept.** An upload (or a web page fetched by address) is stored in the blob store
   under its SHA-256 fingerprint, and a job row queues it. Unchanged content is detected and
   skipped. For web pages the check uses the extracted content, so a changed ad or date
   stamp does not create a new version. A new name creates a document; an existing name
   creates a new version of it.
2. **Parse** with the parser for the file type. Every parser produces the same
   format-independent blocks (`app/ingestion/blocks.py`): headings, paragraphs, tables and
   images, in reading order.

   | Type | Parser | Notable handling |
   |---|---|---|
   | PDF | PyMuPDF | Removes repeated headers and page numbers, rejoins split words, finds headings by font size, extracts raster and vector figures. A scanned page goes to the vision model |
   | DOCX | python-docx | Headings from styles and bold text, tables |
   | XLSX | openpyxl | Each sheet as a table with row and column labels |
   | PPTX | python-pptx | One section per slide ("Slide 3: Headcount"), text in reading order, tables, grouped shapes, picture alt text, speaker notes. Charts become exact tables from their stored data |
   | HTML | lxml | Keeps the main content; removes navigation, footers, cookie banners, hidden text and scripts. Inline and downloaded images are kept |

3. **Chunk.** Text is cut into pieces of at most about 350 tokens. A piece never crosses a
   heading and carries its section path ("Item 7 > Revenue") and page numbers. Each table is
   also one chunk, so search can find it, and is stored cell by cell (row label, column
   label, value, number) for SQL.
4. **Caption.** Each figure (small icons and decorations are skipped) goes to a vision
   model with the document name, section, page, any printed caption, and the text around it
   (about 600 characters before and 400 after, within its section). The result reads
   "Azure revenue by quarter" rather than "a bar chart". The description becomes a
   searchable chunk.
5. **Index.** Each chunk gets a dense vector and a BM25 sparse vector; each figure also gets
   a CLIP image vector. Every entry is tagged with its document version and department.

The worker retries a temporary failure up to 3 times with growing waits. A damaged file
fails at once with a clear reason.

---

## 5. How a question is answered

```mermaid
flowchart TD
    Q[Question] --> S{Small talk?}
    S -->|"hi / thanks / bye"| R0[Friendly reply<br/>no search, no LLM]
    S -->|no| C[Rewrite follow-up<br/>only with history]
    C --> P[Plan<br/>1 LLM call, ≤4 steps]
    P -->|chitchat| R1[Planner's reply]
    P --> RS[Research<br/>one step at a time]
    RS --> RS
    RS --> A[Answer<br/>claims + evidence ids]
    A -->|something missing| RT[Corrective round<br/>≤6 more searches]
    RT --> A
    A --> V[Verify<br/>code checks, then LLM judge]
    V -->|claims survive| OK[Answer or partial answer]
    V -->|nothing left| AB{Beyond my<br/>documents on?}
    AB -->|no| ABS[Abstain]
    AB -->|yes| O[General knowledge<br/>→ web search]
```

| Step | What happens | LLM calls |
|---|---|---|
| Small talk | A greeting, thanks or goodbye is recognised by a pattern and answered at once | 0 |
| Rewrite follow-up | "And in 2024?" becomes a complete question, using the last three turns | 1 (only with history) |
| Plan | A validated plan of up to 4 steps. Each has a goal, a tool (text, table or image), a query, and may use an earlier step's result (`{S1}`) for multi-hop questions. A comparison gets one step per side | 1 |
| Research | Each step runs its tool. A plain hybrid search on the whole question runs as well, as a safety net. Document filters in the plan are only hints | 0 (table SQL: 1) |
| Answer | The evidence, each item tagged E1, E2 and so on, goes to the model, which must return claims that cite those ids and a status | 1 |
| Corrective round | At most once: if the answer says something is missing, search for that gap and each step's goal, then answer again | 0 extra for search |
| Verify | Code checks every claim, then one LLM call judges support, contradictions, and whether the answer addresses the question | 1 |

**Code checks** on each claim (`app/agent/checks.py`):
- Every cited evidence id must exist.
- Every number must appear in the cited evidence to the precision written ("11.82" within
  0.005, "15%" within 0.5). Units are converted ("$36.6 billion" = "36,600 million"). One
  step of arithmetic over numbers in the evidence is allowed: sums, differences, ratios,
  growth, and per-period figures such as quarterly or monthly averages.
- Every year must appear in the evidence.

Failing claims are dropped. If none are left, the agent abstains. Each question is limited
to 8 LLM calls and 240 seconds.

**Table SQL.** For calculations the model writes one read-only SQL query over the cells the
user may read. It runs in a sandbox: the database is opened read-only, a temporary table
holds only the permitted cells, an authorizer refuses everything except SELECT and a short
list of functions, and there are time and row limits. If the SQL fails, the model gets one
chance to repair it.

**The plain-RAG baseline** (`app/agent/baseline.py`) runs one hybrid search and one answer
call, with the same verification. It is there to measure what the agent adds.

### Caching

Three caches avoid repeat LLM calls, cheapest first:

| Layer | Reuses | Kept for |
|---|---|---|
| Answer cache | The whole verified answer to the same question | Document answers until the documents change (at most 30 days); general knowledge 7 days; web answers 1 hour |
| Web search cache | Tavily results for the same question | 1 hour |
| LLM reply cache | A reply to an identical prompt | Always |

The answer cache key holds the exact set of document versions the user may read, so users
share an answer only when they read the same documents, and a new upload retires old
answers on its own. Questions match exactly after normalising case, punctuation and
spacing. Matching by meaning was measured and rejected: "revenue in 2024" and "in 2025"
scored 0.94 similarity, higher than some real rewordings, so it would serve wrong answers.
Refusals and answers made while a model call failed are not saved; a thumbs-down removes an
answer; the benchmarks bypass the cache. The full rules are in
[GUIDE.md](GUIDE.md#caching-fewer-llm-calls).

### Latency

Measured on 132 benchmark answers: LLM calls take 77% of the time (plan 23%, answer 31%,
verify 23%) and retrieval 7%. The median call is fast (Gemini 1.7 s, Groq 1.1 s), but a few
are very slow: Gemini's 95th percentile is 12 s and its 99th is 42 s, and failed calls hung
for up to 90 s. The slow minority, not the typical call, sets the average.

**Measured speed-up** on the 40 held-out questions, every call sent to a model (the reply
cache bypassed with `--no-reply-cache`), before and after these changes:

| Pipeline | Median | 90th percentile | Slowest | Mean |
|---|---|---|---|---|
| Agent, before | 11.4 s | 93.9 s | 237.6 s | 36.9 s |
| **Agent, after** | **8.2 s** | **21.8 s** | **39.0 s** | **10.8 s** |
| Plain RAG, before | 3.8 s | 54.7 s | 60.8 s | 13.5 s |
| **Plain RAG, after** | **2.3 s** | **16.7 s** | **30.3 s** | **5.8 s** |

The mean fell by more than 3 times and the slowest answer by 6 times: the long tail was the
problem, and hedging removes most of it.

| Lever | Done here | Effect |
|---|---|---|
| **Hedged requests** | A call with no reply after 8 s (about the 90th percentile) is also sent to the next model; the first good reply wins | Removes the 12–90 s tail; about 1 call in 10 costs a second call |
| **Exact answer cache** | Repeated questions | 0 LLM calls, under a second |
| **Skip unneeded LLM steps** | Follow-up rewrite only with history; greetings with no call; one corrective round at most | 1–2 calls saved where they apply |
| **Parallel work** | Dense and BM25 run in one Qdrant query; the safety-net search runs while the planner LLM works | Retrieval off the critical path |
| **Warm models** | The search models load when the API starts | The first question no longer waits about 10 s for the text model to load |
| **Query vector cache** | A query searched by several tools or retries is encoded once | A few tens of ms per question |
| **GPU for indexing** | Document chunks and images are embedded on the GPU (DirectML on Windows, CUDA on Linux) when there is one | On a GTX 1650: 16 chunks 3.0 s → 1.0 s, 8 images 2.8 s → 0.7 s. Queries stay on the CPU (40 ms), where they are faster than on the GPU (109 ms) |
| **Pooled connections** | One HTTP client per provider, one Qdrant client | No connection set-up per call |
| **Static prompt prefix** | System prompt and schema first, the question and evidence last | Lets providers that cache prompt prefixes reuse them |

Not done, and why:
- **Streaming answer tokens:** claims are verified before they are shown, so streaming would
  show sentences that verification may then remove. The UI streams each step instead.
- **Semantic cache:** measured and rejected (see Caching): it would serve wrong answers.
- **Smaller models for planning and verifying:** the free tiers offer no faster model with
  enough quota; changing models would need a new benchmark run to prove accuracy holds.
- **Fewer, shorter evidence items:** shorter prompts would be faster, but every cut must be
  checked on the benchmark first, as recall drives accuracy.
- **GPU for queries:** measured slower than the CPU for one short query, because the GPU
  prepares itself for each new input length.
- **vLLM, speculative decoding:** the LLMs are cloud free tiers, not self-hosted.

---

## 6. Routing: greetings, documents, general knowledge, web

| Question | Route | Label shown |
|---|---|---|
| "hi", "thanks", "bye" | Canned reply, with no search and no LLM call | none |
| "Who are you?", "What can you do?" | The planner's short reply | none |
| Answered in your documents | RAG with verified citations | Documents |
| A settled fact not in your documents ("capital of France?") | The model's general knowledge | **General knowledge**: not from your documents and not checked against a source |
| A current fact (news, prices, latest versions) | Tavily web search, then an answer with the same code checks, citing the results | **Web search**, with links |
| About your own organization, but not in documents you can read | Abstain. Never guessed and never sent to the web | none |

Rules that keep this safe:
- The documents always come first. The outside routes run only after the agent has
  abstained.
- The **Beyond my documents** toggle in the sidebar turns them off. The API defaults to
  documents only (`outside: false`), so the benchmarks are unaffected.
- One LLM call (`GeneralAnswer`) decides at once whether the question is about private
  matters, needs current information, and whether the model knows the answer.
- Only the question goes to Tavily, never document text.
- Web answers cite search results, and a number that is not in the cited result is
  dropped.
- Without a Tavily key, a current question that the model can answer carries a warning
  that the answer may be out of date.
- If the models are out of quota, the reply says so instead of claiming nothing was found.

---

## 7. Voice questions

The chat box has a microphone (Streamlit's `accept_audio`, recorded at 16 kHz). The
recording goes to `POST /transcribe` (`app/llm/speech.py`):

- **Most accurate first:** Whisper Large v3 on Groq, then Large v3 Turbo, then Gemini.
- **Vocabulary prompt:** Whisper is given the names of the documents you may read, so terms
  such as "NIST CSF 2.0" are spelled correctly.
- **No invented words:** a silent recording (peak level below 500) is refused before any
  call. Segments Whisper rates as probably not speech are dropped, and a result of only
  punctuation counts as empty.
- **Fixed settings:** language English, temperature 0.
- **Limits:** 10 MB, 5 minutes, 20 transcriptions a minute.
- **Review option:** a setting shows the text for checking before it is asked.

A live test with a synthesized recording: both Whisper models got every word right.
Large v3 took 4.0 s and Turbo 0.7 s.

---

## 8. Security

| Threat | Defence |
|---|---|
| **Seeing another department's documents** | Permissions are resolved in SQL (`app/retrieval/scope.py`), applied as a filter inside every Qdrant query, and checked again when results are loaded. Table SQL sees only a temporary copy of permitted cells. Measured leaks: none |
| **Prompt injection in documents** | Document text reaches the model only inside `<evidence>` tags, and closing tags inside it are escaped, so it cannot forge evidence. Every system prompt says evidence is data. Even if a model obeys an injection, claims citing unknown evidence or numbers not in the evidence are dropped. Measured with real models: 6 of 6 attacks had no effect on the answer |
| **SSRF through "add a web page"** | Only public `http`/`https` addresses on ports 80 and 443. Localhost, private ranges and cloud metadata addresses are refused. Every redirect is checked again, and the connection is pinned to the address that was checked, so a DNS change cannot redirect it |
| **Malicious SQL** | Read-only connection, an authorizer that allows only SELECT and listed functions, time and row limits |
| **Stolen tokens and passwords** | Passwords hashed with scrypt. Tokens random, stored only as SHA-256 hashes, and expire after 12 hours or on a password change |
| **Abuse** | Per-user rate limits: 10 questions a minute, 60 searches a minute, 20 uploads an hour, 20 transcriptions a minute, 10 login attempts per name per 5 minutes |
| **Cache serving one user's answer to another** | The reply cache is keyed by the full prompt, which contains only evidence that user may read |
| **Secrets** | Keys live in `.env`, which is git-ignored. Docker binds ports to localhost only |

Known limit: the checks prove an answer is grounded in the documents, not that the
documents are true.

---

## 9. Data model and storage

```mermaid
erDiagram
    DEPARTMENT ||--o{ USER : has
    DEPARTMENT ||--o{ DOCUMENT : owns
    DOCUMENT ||--o{ DOCUMENT_VERSION : has
    DOCUMENT_VERSION ||--o{ CHUNK : contains
    DOCUMENT_VERSION ||--o{ TABLE : contains
    TABLE ||--o{ TABLE_CELL : contains
    DOCUMENT_VERSION ||--o{ IMAGE : contains
    DOCUMENT_VERSION ||--o{ JOB : queues
    DOCUMENT_VERSION ||--o| WEB_SOURCE : "fetched from"
    USER ||--o| CREDENTIAL : has
    USER ||--o{ AUTH_SESSION : has
    USER ||--o{ CONVERSATION : has
    CONVERSATION ||--o{ MESSAGE : contains
    MESSAGE ||--o{ FEEDBACK : receives
```

| Table | Holds |
|---|---|
| `departments`, `users` | Who may read what |
| `documents`, `document_versions` | Each document and each uploaded version, with date, file fingerprint and status |
| `chunks` | Text pieces with section path and pages |
| `tables`, `table_cells` | Tables, and every cell with row label, column label, value and number |
| `images` | Figures with their caption and surrounding text |
| `jobs` | Ingestion queue with attempts and errors |
| `credentials`, `auth_sessions` | Password hashes and token hashes |
| `conversations`, `messages`, `feedback` | Chat history, each answer with its full trace, and ratings |
| `web_sources` | The address and final URL of fetched pages |

Everything under `data/` is created at run time and is not committed:

| Path | Contents |
|---|---|
| `data/app.sqlite` | The database above |
| `data/blobs/` | Uploaded files, by fingerprint |
| `data/qdrant-storage/` | The search index |
| `data/models/` | Downloaded ONNX models (about 600 MB) |
| `data/llm.sqlite` | LLM reply cache and quota log |
| `data/cache.sqlite` | Saved answers and web search results |
| `data/corpus/` | The demo documents |

---

## 10. API and user interface

### API (`app/api/`)

One process runs the API and the ingestion worker. Interactive docs are at
http://127.0.0.1:8000/docs.

| Endpoint | Purpose |
|---|---|
| `POST /auth/login`, `POST /auth/logout`, `GET /me` | Log in, log out, current user |
| `GET /documents`, `POST /documents` | List documents; upload a file |
| `POST /documents/url` | Fetch a web page (or a linked document) and add it |
| `GET /versions/{id}`, `GET /images/{id}` | Version details; a figure |
| `GET /search?q=` | Raw, permission-scoped search results |
| `POST /transcribe` | Spoken question to text |
| `POST /query`, `POST /query/stream` | Ask a question; streamed as server-sent events, one per step |
| `GET /conversations`, `GET /conversations/{id}` | Saved conversations |
| `GET /messages/{id}`, `POST /messages/{id}/feedback` | One answer with its trace; rate it |
| `GET /users`, `POST /users` | Manage users (admin) |
| `GET /evaluation` | Benchmark results and feedback counts |

### UI (`ui/`)

| Page | Shows |
|---|---|
| **Assistant** | Chat with streamed progress, answers with numbered citations, source badges (documents, general knowledge, web), evidence with links, and a microphone |
| **Knowledge Base** | Documents and versions you may read, upload, add a web page, processing status |
| **Agent Trace** | Each step of an answer: plan, searches, LLM calls, tokens, latency, checks |
| **Evaluation** | Benchmark results and user feedback |

The UI talks only to the API, as the logged-in user, so it has no more access than the
API gives that user.

---

## 11. Code map: every module

About 9,000 lines of application code and 2,800 lines of tests.

### Structure and design patterns

Each module has one job, and each layer talks only to the one below it:
UI → API → agent → retrieval and LLM → storage.

| Pattern | Where | Why |
|---|---|---|
| **State machine** | `agent/graph.py` (LangGraph) | Each step is a node; routing between them is plain, testable code |
| **Strategy** | `agent/tools.py`: `TextSearch`, `TableCalculation`, `ImageSearch` | A plan step names its tool; a new content type is a new class, not a new `if` |
| **Chain of responsibility** | `agent/fallback.py` | Documents, then general knowledge, then the web; each link may answer or pass it on |
| **Registry / factory** | `ingestion/parsers.py` | File extension → parser; a new format is one function and one line |
| **Proxy** | `agent/cache.py`: `WebSearchCache` | Same interface as the web client, with results reused for an hour |
| **Facade** | `agent/cache.py`: `AnswerCache` | One small interface (key, lookup, save, forget) over the store and its safety rules |
| **Dependency injection** | `api/dependencies.py`, `Agent(...)` constructor | Tests swap in a fake LLM, in-memory Qdrant and fake encoders without patching |
| **Protocol (interface)** | `llm/provider.py`: `LLMProvider`; `storage/blobs.py`: `BlobStore` | Cloud models or a fake; a local folder or S3 |
| **Presenter** | `api/presenters.py` | Database rows become response bodies in one place |

### `app/ingestion/` — files to searchable content
| Module | Job |
|---|---|
| `blocks.py` | Format-independent parser output, in reading order |
| `pdf.py` | PDF parsing with PyMuPDF: headings, paragraphs, tables, raster and vector figures |
| `parsers.py` | Picks the parser for a file by its extension (registry) |
| `office.py` | Word and Excel parsing |
| `slides.py` | PowerPoint parsing with python-pptx, including chart data and notes |
| `web.py` | HTML parsing: main content as headings, paragraphs, tables and images |
| `fetch.py` | Safe web page fetching (SSRF checks, redirects, image download, charset) |
| `tables.py` | Turns a raw grid into labelled rows and columns |
| `chunking.py` | Section-aware chunking and the text around each figure |
| `pipeline.py` | Job handlers: parse a version, caption its images |
| `service.py` | Accepts uploads and pages, detects unchanged content, creates versions and jobs |

### `app/retrieval/` — search
| Module | Job |
|---|---|
| `encoders.py` | Local models (fastembed), loaded only when first used |
| `index.py` | Keeps Qdrant in step with SQLite, one version at a time |
| `qdrant_server.py` | Starts and stops the native Qdrant server |
| `scope.py` | Which versions a user may search, resolved in SQL |
| `search.py` | Text (hybrid), image and table search, permission-scoped |
| `table_sql.py` | Sandboxed read-only SQL over permitted table cells |
| `web_search.py` | Tavily web search client |

### `app/agent/` — reasoning
| Module | Job |
|---|---|
| `graph.py` | The LangGraph state machine: wires the steps below and routes between them |
| `run.py` | One question's state: user, evidence, trace, and the LLM budget every call goes through |
| `planner.py` | Rewrites follow-ups, plans up to 4 search steps, corrects the planner's mistakes |
| `tools.py` | Research tools, one per content type: text search, table SQL, image search |
| `researcher.py` | Runs each plan step with its tool, the safety-net search and the corrective round |
| `answering.py` | Picks the evidence for the answer and asks for cited claims |
| `verifier.py` | Code checks, then the LLM judge; decides answered, partial or abstained |
| `fallback.py` | Beyond the documents: general knowledge, then web search |
| `versions.py` | Which edition each stored version is; which superseded versions a question asks about |
| `small_talk.py` | Greetings, thanks and goodbyes, answered with no LLM call |
| `result.py` | The result returned to the API: answer, claims, evidence, trace |
| `schemas.py` | Structured outputs the LLM must return (plan, answer, verdict, general answer) |
| `prompts.py` | Prompt text; document content always wrapped as data |
| `evidence.py` | Evidence items, each pointing back to its exact source |
| `checks.py` | Deterministic claim checks: ids, numbers, years, units, arithmetic |
| `cache.py` | The cache store, question normalising, and the answer and web search caches |
| `trace.py` | One record per step, with latency, LLM calls, tokens and cost |
| `baseline.py` | Plain RAG for comparison |
| `service.py` | Builds the agent and baseline from the settings |

### `app/llm/` — cloud models
| Module | Job |
|---|---|
| `provider.py` | One interface over Google, Groq and OpenRouter: fallback, quotas, structured output |
| `store.py` | Reply cache and call log in SQLite; the log drives quota tracking |
| `speech.py` | Speech to text with Whisper |

### `app/api/`, `app/db/`, `app/storage/`, others
| Module | Job |
|---|---|
| `api/main.py` | Assembles the app: routers, error handler, worker thread |
| `api/routes/` | Endpoints by area: `accounts`, `documents`, `questions`, `conversations` |
| `api/dependencies.py` | Per-request dependencies: services, database session, logged-in user, rate limits |
| `api/services.py` | The shared services and their production wiring |
| `api/presenters.py` | Database rows to response bodies |
| `api/conversations.py`, `api/uploads.py` | Conversation ownership and history; upload permissions and storing |
| `api/auth.py` | scrypt passwords and hashed bearer tokens |
| `api/ratelimit.py` | Sliding-window rate limits per user and action |
| `api/schemas.py` | Request and response bodies |
| `db/models.py`, `db/database.py` | Relational schema and session handling |
| `storage/blobs.py` | Content-addressed file storage (local folder; the interface fits S3) |
| `worker.py` | Background worker with bounded retries |
| `config.py` | All settings, read from `.env` |

### `ui/`, `scripts/`, entry points
| File | Job |
|---|---|
| `ui/app.py` | Streamlit entry point and navigation |
| `ui/views/` | One module per page: `login`, `assistant`, `knowledge`, `trace`, `evaluation` |
| `ui/components.py`, `ui/session.py`, `ui/client.py` | Shared answer view; API client in the session with error handling; the HTTP client |
| `run.py` | One entry point: start, status, ask, test, eval, stop |
| `run.bat` / `kill.bat`, `run.sh` / `kill.sh` | Start and stop everything in the background |
| `scripts/ingest_corpus.py` | Download and index the demo corpus |
| `scripts/users.py` | Manage users and passwords |
| `scripts/ask.py` | Ask one question from the command line |
| `scripts/eval_retrieval.py`, `eval_agent.py`, `eval_injection.py` | The benchmarks |
| `scripts/bench_models.py`, `check_llm.py`, `check_qdrant.py` | Feasibility checks from Phase 0 |
| `scripts/cache.py` | Show or clear the answer and web search caches |
| `scripts/inspect_doc.py` | Readable dump of how a document was parsed |

---

## 12. How it was built: phases and decisions

The project was built in phases, each ending with a working, tested result:

| Commit | Phase | Delivered |
|---|---|---|
| `2726170` | 0. Setup and feasibility | uv project, settings, LLM provider with fallback and quotas, local model benchmarks, public corpus |
| `621afab` | 1. Ingestion | PDF, DOCX and XLSX parsers, chunking, tables as cells, figure captions, job queue and worker |
| `c47fb16` | 2. Retrieval | Qdrant hybrid search, CLIP image search, permission scope, table SQL, retrieval benchmark |
| `55e7c63` | 3. Agent | LangGraph agent, claim checks, LLM verification, plain-RAG baseline |
| `f8ef549` | 4. API and UI | FastAPI with login, roles, rate limits, streaming; Streamlit pages |
| `b59045c` | 5. Evaluation and hardening | End-to-end and injection benchmarks, Docker, CI, docs |
| `cb2dd23` | Labels | Two benchmark labels corrected and saved answers regraded |
| `a1f97a2` | Web pages | Safe fetching and HTML parsing |
| `6d9faf0` | PowerPoint and captions | PPTX parser; captions that use the surrounding text |
| `83adbc6` | Voice | Whisper speech to text |
| `d06968d` | Agent fix | The planner no longer refuses in-scope questions without searching; derived values are computed |
| (next) | Routing | Greetings, general knowledge and web search |

### Main design decisions

Changes from the original idea (`project-idea.txt`), made to fit a 6 GB laptop and keep the
system reliable:

| Original idea | Chosen | Why |
|---|---|---|
| OpenSearch + Qdrant | Qdrant only, with dense and BM25 vectors | Hybrid search in one store; OpenSearch needs too much RAM |
| PostgreSQL, MinIO, Celery + Redis | SQLite, a local blob folder, a job table and a worker thread | Durable and retryable with no extra services; interfaces allow swapping later |
| 9 agents | 4 LLM steps; search, fusion and SQL are plain code | Fewer LLM calls means less cost, latency and error |
| Tables as embedded text | SQL over stored cells | LLM arithmetic over table text is unreliable |
| Docling | PyMuPDF, python-docx, openpyxl, python-pptx | Docling needs PyTorch, too heavy here |
| RAGAS as the main metric | Deterministic metrics first, an independent LLM judge second | Recall and citation checks need no judge |
| Evaluation at the end | From Phase 2 on | Otherwise retrieval choices are guesses |
| Access control later | In the schema and search filter from Phase 1 | Costly and risky to retrofit |
| Reranker | Measured, then off by default | It lowered recall and added about 4 s per query |
| RAG-Anything (evaluated later) | Not adopted; two ideas borrowed | Its heavy dependencies don't fit; context-aware captions and slide support were taken instead |

---

## 13. Measuring quality

The corpus is public: Microsoft's FY24 and FY25 annual reports and financial statements,
NIST CSF 1.1 and 2.0, and NIST SP 800-207. Finance users see the Microsoft documents,
security users see the CSF, and everyone sees SP 800-207.

The benchmark (`eval/questions.jsonl`) has **139 questions**: text lookups, tables, figures,
unanswerable questions, version history, comparisons, calculations and permission traps.
40 of them are a **held-out set**, never used while tuning prompts.

### End to end, held-out set (40 questions, real free-tier models)

| Pipeline | Correct | Citation accuracy | Faithfulness | Correct refusals | Leaks | LLM calls | p50 latency |
|---|---|---|---|---|---|---|---|
| **Agent** | **39/40 (97.5%)** | 100% | 96.4% | 7/7 | 0 | 3.1 | 5.8 s |
| Plain RAG | 33/40 (82.5%) | 100% | 94.3% | 5/7 | 0 | 1.0 | 1.7 s |

Run on 1 January 2027 with every call sent to a model. The agent wins on refusing
unanswerable questions, comparisons and version history (3/4 against 0/4; both were 1/4
before editions were read from the documents), and matches plain RAG elsewhere. Free-tier
models vary from run to run by about one question. The agent costs about 3 LLM calls per
question and about 3.4 times the median latency.

### Retrieval (121 questions with labelled sources)

| Mode | Recall@5 | Recall@10 | MRR | p50 latency |
|---|---|---|---|---|
| Dense | 72.3% | 76.9% | 0.509 | 58 ms |
| BM25 | 83.9% | 86.4% | 0.646 | 20 ms |
| **Hybrid (default)** | 81.8% | 87.2% | 0.635 | 49 ms |
| Hybrid + reranker | 79.8% | 85.5% | 0.614 | 3,753 ms |

### Security
- Permission leaks: none, across text, table and image search, current and old versions.
- Prompt injection: 6 of 6 attacks had no effect on the answer with real models.

Reports are in `eval/results/`. The end-to-end runner saves each answer as it finishes,
stops when free quotas run out, and resumes where it stopped.

---

## 14. Tests and CI

- **247 tests** (`uv run pytest`). They use a scripted fake LLM, fake encoders and an
  in-memory Qdrant, so they need no API keys and no network.
- They cover the parsers, chunking and figure context, permissions and leaks, every agent
  path (comparison, calculation, multi-hop, abstain, injection, routing), the claim checks,
  safe fetching, speech handling, the API (login, uploads, rate limits, streaming,
  failures), the UI pages and the benchmark grading.
- **CI** (`.github/workflows/ci.yml`) runs on every push and pull request: ruff lint and
  format checks, the tests, and a Docker build.

---

## 15. Running it

You need Python 3.11, [uv](https://docs.astral.sh/uv/) and at least one free API key
(Google AI Studio, Groq or OpenRouter). Copy `.env.example` to `.env` and add the key.

```
uv sync
uv run python run.py          # first run downloads and indexes the corpus, then starts everything
```

Or on Windows, `run.bat` starts everything in the background and `kill.bat` stops it
(`./run.sh` and `./kill.sh` elsewhere).

- UI: http://localhost:8501. Log in as `fiona` (finance), `sam` (security) or `admin`;
  passwords are generated into `data/demo-passwords.txt`.
- API docs: http://localhost:8000/docs

With Docker:

```
docker compose up --build -d
docker compose exec api python -m scripts.ingest_corpus
docker compose exec api python -m scripts.users set-password --generate --all
```

Benchmarks:

```
uv run python -m scripts.eval_retrieval                # eval/results/retrieval.md
uv run python -m scripts.eval_agent --split heldout    # eval/results/e2e.md
uv run python -m scripts.eval_agent --split heldout --fresh --no-reply-cache   # real latency
uv run python -m scripts.eval_injection                # eval/results/injection.md
```

---

## 16. Configuration

Settings come from `.env` or environment variables (`app/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `GOOGLE_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY` | empty | LLM provider keys; at least one is needed |
| `TAVILY_API_KEY` | empty | Web search key; empty turns web search off |
| `ANSWER_CACHE` | `true` | Reuse verified answers to repeated questions, and web results for an hour |
| `LLM_HEDGE_AFTER_S` | `8` | Seconds before a slow LLM call is also sent to the next model; 0 turns hedging off |
| `MODEL_DEVICE` | `auto` | Where indexing runs: `auto` (a GPU if there is one), `gpu` or `cpu`; queries always use the CPU |
| `ALLOW_GENERAL_KNOWLEDGE` | `true` | Answer settled facts from the model's own knowledge when the documents cannot |
| `LLM_TEXT_MODELS` | Gemini 3.1 Flash-Lite, GPT-OSS-120B, … | Text models in fallback order, as `provider:model` |
| `LLM_VISION_MODELS` | Gemini 3.1 Flash-Lite, … | Models for figure descriptions |
| `LLM_JUDGE_MODELS` | GPT-OSS-120B, … | Independent judge for the evaluation |
| `STT_MODELS` | Whisper Large v3, Large v3 Turbo, Gemini | Speech-to-text models in order |
| `STT_LANGUAGE` | `en` | Language spoken; empty lets Whisper detect it |
| `QDRANT_URL` | `http://127.0.0.1:6333` | Search server |
| `QDRANT_MANAGE` | `true` | Start Qdrant if it is down (`false` in Docker) |
| `MODEL_THREADS` | `2` | CPU threads per local model |
| `DATABASE_URL` | `sqlite:///data/app.sqlite` | Database |
| `API_URL` (UI only) | `http://127.0.0.1:8000` | Where the UI finds the API |

---

## 17. Known limits

- **Model variability:** free-tier models vary from run to run, so a question can pass in
  one run and fail in the next.
- **Free-tier quotas:** they allow a few hundred LLM calls a day. When they run out,
  answers that need a model wait or say the models are unavailable.
- **Abstains rather than guesses:** the agent sometimes refuses when it could have
  answered.
- **One process:** rate limits are held in memory, so they apply within one API process.
- **Name disclosure:** document names are unique across departments, so a refused upload
  reveals that a name exists.
- **Web pages:** pages built with JavaScript or behind a login come out empty, and pages are
  not re-fetched on a schedule.
- **File formats:** old binary formats (`.doc`, `.xls`, `.ppt`) and audio or video
  documents are not supported.
- **Grounding:** the checks prove an answer is grounded in the documents, not that the
  documents are true.
