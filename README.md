# Agentic Multimodal RAG with Verified Citations

Ask questions across PDF, Word, Excel and PowerPoint documents and web pages, including
their charts and tables. Each
answer cites its sources, and code checks every citation before the answer is shown. When
the evidence is not good enough, the system says so instead of guessing. Each user sees only
the documents their department may read.

The system runs on a 6 GB Windows laptop; a GPU is optional. Local ONNX models handle search
(indexing uses the GPU when there is one), and free-tier cloud LLMs handle reasoning.

## What it does

- **Ingestion**: PDF, DOCX, XLSX and PPTX files and web pages are parsed into text chunks,
  tables and figures. Figures get captions from a vision model, which also sees the text
  around each figure, so it can name what the figure shows. PowerPoint charts are read from the data
  stored in the file, so their numbers are exact. A web page is added by its address:
  the server fetches it, keeps the main content (no menus, footers or cookie banners) and
  stores it with its images as a snapshot. Each upload becomes a new version of its
  document, and older versions stay searchable for questions about history.
- **Hybrid search**: dense vectors (bge-small) and BM25 run in Qdrant and are fused with
  RRF. CLIP handles text-to-image search. Department permissions are a filter inside every
  query, never a step the LLM controls.
- **Tables by SQL**: for calculations, the LLM writes read-only SQL over the table cells
  the user may read. The SQL runs in a sandbox that allows nothing but reads of a temporary
  copy of those cells. Numbers come from the database, not from LLM arithmetic.
- **Agent** (LangGraph): plan, then search each step (text, table or image), then answer
  with claims. If the answer is incomplete, one more round of searches runs, then the
  answer is verified. The agent searches each side of a comparison separately and can feed
  one step's result into the next.
- **Verification**: code checks every claim. Its cited evidence ids must exist, and every
  number and year must appear in the cited text, to the precision the claim writes it.
  Units and one step of arithmetic are allowed. Then one LLM call judges support and
  contradictions. A claim that fails is dropped. When no claim is left, the agent abstains.
- **API and UI**: FastAPI with login, roles, rate limits, uploads, streamed answers,
  conversations with follow-up questions, and feedback. A Streamlit UI shows the assistant,
  the knowledge base, each answer's step-by-step trace, and the evaluation results.
- **Routing beyond the documents**: greetings get a friendly reply without a search.
  Questions are answered from the documents first, with verified citations. Only when the
  documents have no answer, and the user allows it, settled facts come from the model's
  general knowledge and current ones from a web search (Tavily), with links. Such answers are
  clearly labelled, and questions about the user's own organization are never answered
  from outside the documents.
- **Caching**: a repeated question gets its saved, verified answer back with no LLM call
  and no search. Answers are shared only between users who can read exactly the same
  documents, and expire when those documents change (web answers after an hour). Questions
  must match exactly after normalising case and punctuation: matching by meaning was
  measured and gave wrong answers ("revenue in 2024" looks like "in 2025").
- **Voice questions**: press the microphone in the question box and speak. Whisper Large v3
  (on Groq's free tier) transcribes it, told the names of the documents you may read so
  terms like "NIST CSF 2.0" come out spelled right. Silent recordings are refused instead
  of letting Whisper invent words, and you can review the text before it is asked.

```
Upload -> blob store + job row -> worker: parse -> chunk -> caption -> embed -> Qdrant + SQLite

Question -> rewrite follow-up -> plan -> search (text | table SQL | image, per step)
         -> answer (claims + evidence ids) -> [one corrective search round]
         -> verify (code checks, then LLM judge) -> answer | partial | abstain
```

## Results

The corpus is public: Microsoft's FY24 and FY25 annual reports and financial statements,
NIST CSF 1.1 and 2.0, and NIST SP 800-207. Finance users see the Microsoft documents,
security users see the CSF, and everyone sees SP 800-207.

The benchmark (`eval/questions.jsonl`) holds 139 questions:

| Type | Count |
|---|---|
| Text lookups | 45 |
| Tables | 26 |
| Figures | 15 |
| Unanswerable | 14 |
| Version history | 13 |
| Comparisons | 11 |
| Calculations | 11 |
| Permission traps | 4 |

40 of the questions are a held-out set, never used while tuning prompts.

### End to end: agent vs plain RAG

Held-out set, 40 questions, real free-tier models (`eval/results/e2e.md`):

| Pipeline | Correct | Citation accuracy | Faithfulness | Correct refusals | False refusals | Leaks | LLM calls | p50 latency |
|---|---|---|---|---|---|---|---|---|
| **Agent** | **37/40 (92.5%)** | 100% (57 claims) | 100% | 7/7 | 3/32 | 0 | 3.2 | 5.8 s |
| Plain RAG | 34/40 (85.0%) | 100% (58 claims) | 93.1% | 5/7 | 2/32 | 0 | 1.0 | 2.1 s |

Run on 1 January 2027 with every call sent to a model (`--fresh --no-reply-cache`). Both
pipelines beat the targets of 95% citation accuracy and 90% faithfulness.

The agent wins on refusing unanswerable questions (6/6 against 4/6) and comparisons (3/3
against 2/3), and matches plain RAG everywhere else except version history, where both
score 1/4. Free-tier models vary from run to run: the run before scored the agent 34/40.
Two fixes came between them: the verifier no longer refuses an answer its LLM judge calls
off-topic without saying why, and evidence says "stored version 1" instead of "v1", which
the judge had read as "not CSF 1.1". The grader also now accepts typographic hyphens
("three‑year").

The agent's cost is about 3 LLM calls per question and roughly 2.7 times the median latency
(5.8 s against 2.1 s).

Two benchmark labels were corrected after the run, and the saved answers were regraded
without calling the models again (`python -m scripts.eval_agent --report`):
- **c06** now accepts the exact effective tax rates from the table (18.2% for FY2024 and
  17.6% for FY2025), as well as the rounded "18%" from the report's text.
- **u04** now accepts the answer that CSF 2.0 sets no password rules, as well as a refusal.
  It no longer counts as a question that must be refused, so there are 7 of those.

Before the corrections, the agent scored 35/40 and plain RAG 33/40.

Definitions:
- **Correct**: the expected status, every expected fact in the answer, and no evidence
  from a document the user may not read.
- **Citation accuracy**: shown claims whose citations, numbers and years pass the code
  checks.
- **Faithfulness**: shown claims that a different model judges supported by the text they
  cite.

### Retrieval (121 questions with labelled sources)

| Mode | Recall@5 | Recall@10 | MRR | p50 latency |
|---|---|---|---|---|
| dense | 72.3% | 76.9% | 0.509 | 58 ms |
| BM25 | 83.9% | 86.4% | 0.646 | 20 ms |
| **hybrid (default)** | 81.8% | 87.2% | 0.635 | 49 ms |
| hybrid + MiniLM rerank | 79.8% | 85.5% | 0.614 | 3,753 ms |

Hybrid search finds the source in the top 5 for 98% of text questions, 100% of figure
questions and 85% of table questions. It does so for only about half of comparison and
calculation questions, because one search has to surface both sides. That is why the agent
plans one search per side. Full report: `eval/results/retrieval.md`.

### Security

- **Permission leaks**: none, in text, table and image search, across current and old
  versions.
- **Prompt injection, with real models**: 6/6 attacks had no effect on the answer. In one case the model did write a claim from a forged evidence tag, and the code checks dropped it (`eval/results/injection.md`).
  The cases are planted instructions in documents:
  - changing a fact
  - a forged evidence tag
  - extracting the system prompt
  - exfiltrating data through an image link
  - reaching another department's documents
  - a user asking the agent to ignore the documents
- **Fetching web pages**: only public `http`/`https` addresses on the standard ports.
  Localhost, private networks and cloud metadata addresses are refused, every redirect is
  checked again, and the connection goes to the address that was checked, so a DNS change
  cannot redirect it to an internal machine.
- **Defences**:
  - Document text is wrapped and escaped as data.
  - Each system prompt tells the model never to follow instructions found in documents.
  - Claims that cite unknown evidence, or numbers the evidence does not contain, are
    dropped.
  - Permissions are enforced in code.
  - The reply cache is keyed by the full prompt, so one user is never served an answer
    built from another user's evidence.
- **Known limit**: the checks prove that an answer is grounded in the documents, not that
  the documents are true. A document that states a false number in plain digits passes the
  number check. Only the LLM contradiction check can catch it.

## Run it

You need Python 3.11, [uv](https://docs.astral.sh/uv/) and at least one free API key:
Google AI Studio, Groq or OpenRouter. Copy `.env.example` to `.env` and fill in the key.

The full walkthrough, covering setup, each UI page, the API and how every stage works, is in
[GUIDE.md](GUIDE.md). A complete overview of the project, including its architecture,
technology choices, every module and how it was built, is in [PROJECT.md](PROJECT.md).

### Quickest way

```
uv sync
uv run python run.py          # first run downloads and indexes the corpus, then starts everything
uv run python run.py --help   # status, ask, test, eval, stop
```

Or in the background: `run.bat` / `kill.bat` on Windows (`./run.sh` / `./kill.sh` elsewhere) start and stop everything. The UI is at
http://localhost:8501 and the API docs are at http://localhost:8000/docs.

### With Docker

```
docker compose up --build -d
docker compose exec api python -m scripts.ingest_corpus     # downloads and indexes the corpus
docker compose exec api python -m scripts.users set-password --generate --all
docker compose exec api cat data/demo-passwords.txt
```

Open http://localhost:8501 and log in as `fiona` (finance), `sam` (security) or `admin`.

### Without Docker (Windows)

Put the Qdrant server binary in `data/qdrant-server/qdrant.exe`. The app starts it when
needed. Then run:

```
uv sync
uv run python -m scripts.ingest_corpus
uv run python -m scripts.users set-password --generate --all   # writes data/demo-passwords.txt
uv run uvicorn app.api.main:app --port 8000                     # API + ingestion worker
uv run streamlit run ui/app.py                                   # http://localhost:8501
```

### Tests and benchmarks

```
uv run pytest                                          # no API keys needed
uv run python -m scripts.eval_retrieval                # eval/results/retrieval.md
uv run python -m scripts.eval_agent --split heldout    # eval/results/e2e.md; resumes after quota stops
uv run python -m scripts.eval_injection                # eval/results/injection.md
```

Free-tier quotas allow a few hundred LLM calls a day. The end-to-end runner saves each row
as it finishes and continues where it stopped.

## Design choices

| Choice | Why |
|---|---|
| Qdrant only, dense + BM25 sparse vectors with RRF | Hybrid search in one store; OpenSearch needs too much RAM |
| SQLite, with a job table and a worker thread | Durable, retryable ingestion with no extra services |
| 4 LLM steps; search, fusion and SQL are plain code | Fewer LLM calls means less cost, latency and error |
| SQL over table cells for calculations | LLM arithmetic over table text is unreliable |
| Code checks before an LLM judge | Deterministic, and cannot be talked out of a result |
| ONNX models through fastembed, no PyTorch | Fits in the RAM of a 6 GB laptop |
| No MiniLM reranker by default | Measured: it lowered recall and added about 4 s per query |

## Layout

```
app/ingestion   parsers (PyMuPDF, python-docx, openpyxl, python-pptx, lxml for HTML), safe web fetch,
                chunking, tables, captions
app/retrieval   encoders, Qdrant index, hybrid search, permission scope, table SQL
app/agent       LangGraph agent: planner, research tools, answering, verifier, fallback,
                caches, trace, plain-RAG baseline
app/llm         cloud provider with fallback, quota tracking and reply cache
app/api         FastAPI app: routers by area, dependencies, presenters, auth, rate limits
ui/             Streamlit app: one module per page, shared components, API client
scripts/        corpus ingest, users, benchmarks
eval/           questions and results
```

## Limits

- The free-tier models vary run to run. A question can pass in one run and fail in the
  next because the answer is worded differently.
- Rate limits are held in memory, so they apply within one API process only.
- Document names are unique across departments, so a refused upload reveals that a
  document of that name exists.
- The plain-RAG baseline ignores conversation history.
- Web pages are read as the server sends them. Pages that build their content with
  JavaScript, or sit behind a login, come out empty; save such a page from the browser and
  upload the HTML file instead. A page is not re-fetched on its own: add the address again
  to store a new version.
