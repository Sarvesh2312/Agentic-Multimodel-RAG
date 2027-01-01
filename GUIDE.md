# Project Guide: How It Works and How to Use It

This guide explains the whole system:
- what it does
- how to set it up and run it
- how to use each part
- what happens inside when you upload a file or ask a question

For results and a short overview, see `README.md`.

---

## 1. What the system is

It is a question-answering assistant over a company's documents. You ask a question in plain
English. It searches PDF, Word, Excel and PowerPoint files and web pages, including their tables and charts, and
answers with **citations**: every statement points to the exact page, table or figure it
came from.

Three things set it apart from a plain chatbot over documents:

1. **It checks its own answer.** Before you see a statement, code confirms that:
   - the cited source exists
   - every number and year in the statement appears in that source

   A second model then judges whether the source supports the statement. Statements that
   fail are removed.
2. **It says "I don't know".** If the documents don't contain the answer, it says so
   instead of guessing.
3. **It respects permissions.** Each user belongs to a department and sees only their
   department's documents plus public ones. The permission filter sits in the search code,
   so no prompt can talk the system past it.

The demo corpus is public:

| Document | Department | Who can read it |
|---|---|---|
| Microsoft Annual Report 2024 and 2025 | finance | fiona, admin |
| Microsoft Financial Statements FY24 and FY25 (Excel) | finance | fiona, admin |
| NIST Cybersecurity Framework, versions 1.1 and 2.0 | security | sam, admin |
| NIST SP 800-207 Zero Trust Architecture | none (public) | everyone |

---

## 2. Quick start

### What you need

- **Python 3.11** and **uv**. Install uv from <https://docs.astral.sh/uv/>.
- **At least one free API key**. Google gives the best results, because it also reads images.

  | Provider | Where to get a key |
  |---|---|
  | Google AI Studio | <https://aistudio.google.com/apikey> |
  | Groq | <https://console.groq.com/keys> |
  | OpenRouter | <https://openrouter.ai/keys> |

- **The Qdrant server** (the search database), unless you use Docker:
  1. Download the Windows binary from <https://github.com/qdrant/qdrant/releases>.
  2. Save it as `data/qdrant-server/qdrant.exe`.

  The app starts Qdrant by itself when needed.
- About **2 GB of free memory** while running. The search models run locally on the CPU.

### Steps

```
uv sync                          # install the dependencies
copy .env.example .env           # then open .env and paste at least one key
uv run python run.py             # first run sets everything up, then starts the app
```

The first run takes about 10–15 minutes. It does the following:
1. Downloads the seven public documents and checks their fingerprints (SHA-256).
2. Parses them and asks the vision model to describe their charts and diagrams.
3. Builds the search index.
4. Creates the demo users with random passwords, written to `data/demo-passwords.txt`.

Later runs start in about a minute.

When the terminal prints **Ready**, the browser opens <http://localhost:8501>. Log in with a
name and password from `data/demo-passwords.txt`. Press **Ctrl+C** in the terminal to stop.

### Start and stop in the background

| | Windows | Linux / macOS / Git Bash |
|---|---|---|
| Start everything | `run.bat` (or double-click it) | `./run.sh` |
| Stop everything | `kill.bat` | `./kill.sh` |

Start runs Qdrant, the backend and the UI in the background, then returns. Stop ends the
UI, the backend and the Qdrant server this project started.

| Address | What |
|---|---|
| <http://localhost:8501> | **The app (UI)** |
| <http://localhost:8000/docs> | The backend API, with interactive documentation |

Logs go to `data/logs/` (`api.log`, `ui.log`; on Windows errors are in `*.err.log`). The
first start also does the one-time setup.

### Every command of `run.py`

| Command | What it does |
|---|---|
| `uv run python run.py` | Set up on first use, then start the API and the UI |
| `uv run python run.py setup` | Download and index the corpus, create demo passwords (safe to repeat) |
| `uv run python run.py setup --no-captions` | Same, without figure descriptions (saves API quota) |
| `uv run python run.py status` | Show what is configured and running |
| `uv run python run.py ask "question" --user fiona` | Ask one question in the terminal |
| `uv run python run.py ask "question" --baseline` | Also show the plain-RAG answer, to compare |
| `uv run python run.py test` | Lint and run all tests (no API key needed) |
| `uv run python run.py eval` | Retrieval benchmark (`eval e2e`, `eval injection`, `eval all` for the rest) |
| `uv run python run.py stop` | Stop the Qdrant server the project started |

---

## 3. Using the app

### Users and permissions

| User | Department | Sees |
|---|---|---|
| `admin` | all (administrator) | everything; can create users |
| `fiona` | finance | Microsoft documents + public documents |
| `sam` | security | NIST CSF + public documents |

To try the permissions, log in as fiona and ask "What are the CSF 2.0 Tiers?". She gets "not
enough evidence", because the CSF belongs to security. Sam gets the answer.

To add users or reset passwords:

```
uv run python -m scripts.users add dana --department finance
uv run python -m scripts.users set-password dana           # asks for the password
uv run python -m scripts.users list
```

### Assistant page

This is where you ask questions. Type a question in the box at the bottom, or press the
**microphone** in the box and speak it. Each step of the agent appears as it happens:
1. plan
2. searches
3. answer
4. verification

Then the answer appears. Each statement ends with markers such as **[E1]**. Open **Sources**
under the answer to see the exact text, table rows or figure behind each marker, with the
document, version and page. **Removed by verification** lists any statements that were
dropped, with the reason.

An answer comes back with one of three statuses:

| Status | Meaning |
|---|---|
| answered | Every part of the question is covered by checked statements |
| partial | Some parts are covered; the missing part is named |
| abstained | Not enough evidence in the documents you may read; nothing is guessed |

Other controls:
- **Follow-up questions work.** After "What was Microsoft's revenue in fiscal 2025?" you can
  ask "And in 2024?". The system rewrites the follow-up into a full question first.
- **Agent / Plain RAG switch** (sidebar). Plain RAG is a simple baseline: one search and one
  answer, with no planning and no checks. Use it to compare.
- **Thumbs up or down** under an answer records feedback, which the Evaluation page counts.
- **Conversations** are saved; reopen them from the sidebar.

Good questions to try (log in as admin):

| Kind | Question |
|---|---|
| Lookup | How much did Microsoft Cloud revenue grow in fiscal year 2025? |
| Table | What were Microsoft's diluted earnings per share for fiscal year 2025? |
| Calculation | By what percentage did Microsoft's total revenue grow from fiscal year 2024 to fiscal year 2025? |
| Comparison | Compare Azure and other cloud services revenue growth in fiscal 2024 and fiscal 2025. |
| Figure | What are the steps for creating and using a CSF Organizational Profile? |
| Old version | In version 1.1 of the Cybersecurity Framework, what were the Functions of the Framework Core? |
| Unanswerable | What was Microsoft's revenue in fiscal year 2030? (it should refuse) |

### Knowledge Base page

This page lists the documents you may read, with their versions and processing status.

To upload a document:
1. Choose a PDF, Word, Excel or PowerPoint file, or a web page saved as HTML (up to 50 MB).
2. Give it a document name.
   - A **new name** creates a new document.
   - An **existing name** adds a **new version** of it. The newest version answers by
     default; older versions remain available for "what did version 1 say" questions.
3. Set the date the content refers to.

Members can upload only to their own department. Admins can upload anywhere, and can leave
the department empty to make a document public.

After the upload, the status moves from *queued* to *ready*, usually within a minute;
press **Refresh** to update it. Figure descriptions arrive shortly after.
A damaged file is marked *failed* with the reason.

To add a web page, open **Add a web page** and paste its address, for example
`https://documentation.ai/blog/how-to-write-a-user-manual`.
- The document name defaults to the page's title, and the date to the date in the page's
  metadata. You can type your own for either.
- The server keeps the page's main content: headings, paragraphs, lists, tables and images.
  Menus, headers, footers, cookie banners, "On this page" lists and scripts are dropped.
- The page and its images are stored as a snapshot, so answers keep citing what the page
  said when it was added, even if the site changes later.
- Add the same address again to check for changes. A new version is stored only if the
  content changed; ads or tracking code that change on every load do not count.
- A link to a PDF, Word, Excel or PowerPoint file works too; it is stored as that file type.
- You can also upload a page saved from the browser as an `.html` file. Use this for pages
  that need a login or that build their content with JavaScript.

The **Source** column shows the address each web version came from.

#### Greetings, general questions and web search

The assistant decides what can answer each message:

| Message | Answered by | Shown as |
|---|---|---|
| A greeting, thanks or goodbye ("hi", "thanks") | A friendly reply, with no search and usually no model call | Just the reply |
| A question about you ("what can you do?") | A short reply from the planner | Just the reply |
| A question your documents answer | The documents, with verified citations | **Answered** or **Partial answer** |
| Not in your documents, but a settled fact ("What is the capital of France?") | The model's general knowledge | **General knowledge**: not from your documents and not checked against a source |
| Not in your documents and about recent or changing facts (news, prices, latest versions) | A web search, answered from the results | **Web search**, with links under **Sources** |
| About your own organization, but not in the documents you can read | Nothing: it refuses | **Not enough evidence** |

- The documents are always searched first. General knowledge and the web are used only
  when the documents have no answer.
- Web answers go through the same code checks as document answers. Each statement must
  cite a result, and a number not in that result is removed.
- Questions about your own organization (its people, policies or data) are never guessed
  and never sent to a web search, even if the documents you can read do not answer them.
- Turn **Beyond my documents** off in the sidebar to get answers from your documents only.
  The benchmarks always run in documents-only mode.
- Web search needs a free Tavily key: sign up at <https://app.tavily.com>, then put
  `TAVILY_API_KEY=...` in `.env` and restart. The free plan gives 1,000 searches a month.
  Without a key, questions that need current facts are answered from general knowledge if
  the model knows them, with a warning that the answer may be out of date.
- Web search sends only your question to Tavily, never document text.

#### Asking by voice

Press the microphone in the question box, speak, and press it again to stop. The browser
asks once for permission to use the microphone; this works on `localhost` without HTTPS.
- The recording goes to the API, which sends it to **Whisper Large v3** on Groq, the most
  accurate Whisper model, and asks the transcribed text as your question. The question shows
  "Spoken, transcribed by whisper-large-v3" under it.
- To check the text before it is asked, turn on **Check spoken questions first** in the
  sidebar. The text then appears in a box where you can correct it, then press **Ask**.
- Whisper is told the names of the documents you may read and the corpus' terms (Azure,
  NIST CSF, zero trust, ...), so these come out spelled right. Names of documents you may
  not read are never sent.
- If Whisper Large v3 is unavailable, Whisper Large v3 Turbo is used, then Gemini.
- A silent recording, or one too faint to hold speech, is refused with "no speech was
  heard" instead of being sent. Whisper tends to invent words like "Thank you for
  watching" in silence; parts it rates as probably not speech are dropped.
- Recordings may be up to 5 minutes. The audio is not stored. Like questions, it is sent
  to a cloud model, so speak only what you would type.
- English is assumed for best accuracy (`STT_LANGUAGE=en`). Set `STT_LANGUAGE=` (empty)
  in `.env` to let Whisper detect the language, or set another code such as `de`.

### Agent Trace page

This page shows how one answer was produced:
- the **plan** (sub-questions and the tool chosen for each)
- every **step**, with its inputs, the evidence found, the time it took and the tokens used
- every **claim**, with the result of each check and the reason any claim was dropped

Use it to understand or debug an answer.

### Evaluation page

This page shows benchmark results:
- the agent against plain RAG on the held-out and development question sets
- results by question type, and every answer
- the retrieval benchmark
- the feedback counts

---

## 4. How it works inside

### The big picture

```
                    ┌──────────── upload ────────────┐
                    ▼                                │
  file ─► blob store + job ─► worker: parse ─► chunk ─► caption figures ─► embed ─► Qdrant
                                     │                                             + SQLite
                                     └─► tables stored cell by cell in SQLite

  question ─► rewrite follow-up ─► plan ─► search each step ─► answer with claims
                                    (text | table SQL | image)        │
                                                                      ▼
                                   [one extra search round if the answer is incomplete]
                                                                      ▼
                                         verify: code checks ─► LLM judge ─► show / abstain
```

The application is split into these parts:

| Part | Folder | Job |
|---|---|---|
| Ingestion | `app/ingestion/` | Turn files into chunks, tables and figures |
| Worker | `app/worker.py` | Run ingestion jobs in the background, with retries |
| Retrieval | `app/retrieval/` | Search: vectors, keywords, images, table SQL, permissions |
| Agent | `app/agent/` | Plan, search, answer, verify (LangGraph) |
| LLM provider | `app/llm/` | Call cloud models, with fallback, quotas and a reply cache |
| API | `app/api/` | FastAPI: login, upload, search, questions, conversations |
| UI | `ui/` | Streamlit pages that call the API |
| Storage | `app/db/`, `app/storage/` | SQLite tables and the file store |

### Step 1: Ingestion (upload → searchable)

1. **Upload.** The file is saved in the blob store (`data/blobs/`) under its SHA-256
   fingerprint. A row in the `jobs` table queues it.
   - The same file uploaded twice is detected and skipped. For web pages the comparison
     uses the extracted content, not the raw bytes.
   - A web page is fetched first (`app/ingestion/fetch.py`). Only public `http`/`https`
     addresses on ports 80 and 443 are allowed. Localhost, private networks and cloud metadata
     addresses (169.254.169.254) are refused, every redirect is checked again, and the
     connection goes to the IP address that was checked. Pages may be up to 10 MB; up to 25
     images from the main content are downloaded (5 MB each) and stored inside the page.
   - A file with a new name creates a new document; with an existing name it creates a new
     version of that document.
2. **Parse.** A background worker picks up the job, using the parser that matches the file
   type:

   | File type | Parser | What it extracts |
   |---|---|---|
   | PDF | PyMuPDF | Text with its layout. Repeated headers and page numbers are removed, words split across lines are rejoined, and headings are detected from font size. A page that is only a scanned image is sent to the vision model to transcribe |
   | Word | python-docx | Paragraphs, headings (from styles and bold text) and tables |
   | Excel | openpyxl | Each sheet as a table, keeping row and column labels |
   | PowerPoint | python-pptx | Each slide as a section named after its title ("Slide 3: Headcount"); text boxes and bullets in reading order, tables, pictures (with their alt text), and speaker notes. Charts are read from the data stored in the file, so their values are exact table cells. In citations, the page is the slide number |
   | Web page (HTML) | lxml | The main content (`<article>` or `<main>` when the page marks it): headings, paragraphs, lists, tables (merged cells repeated) and images. Navigation, footers, cookie banners, hidden text and scripts are removed |

   A damaged file fails at once with a clear message. A temporary error is retried up to 3
   times, with growing waits.
3. **Chunk.** Text is cut into pieces of at most about 350 tokens.
   - A piece never crosses a heading.
   - Each piece carries its section path, for example "Item 7 > Revenue", plus page numbers.
   - Tables become one chunk each, so search can find them. They are also stored **cell by
     cell** in SQLite (row label, column label, value, number) for exact calculations.
4. **Caption.** Each figure is sent to a vision model, which writes a description. Small
   icons and decorative images are skipped. The description becomes a searchable chunk, so
   a question about a diagram can find it.
   - The model also gets the document name, section and page, any caption printed near
     the figure, and the text around it in the same section (about 600 characters before
     and 400 after). It can then write "Azure revenue by quarter" instead of "a bar chart".
     That text goes inside `<context>` tags as data, and instructions in it are ignored.
5. **Embed and index.** Every chunk gets two vectors, and every figure a third, all stored
   in Qdrant:

   | Vector | Model | Good for |
   |---|---|---|
   | Dense | bge-small | Meaning |
   | Sparse | BM25 | Exact words and numbers |
   | Image | CLIP | Figures, so text can find pictures |

   Each entry is tagged with its document version and access rights.

### Step 2: Search

Three search tools exist, all limited to what the user may read:

- **Text search (hybrid)**:
  1. A dense search and a BM25 search run inside Qdrant.
  2. Their rankings are merged by reciprocal rank fusion (RRF).

  Dense search understands paraphrases; BM25 nails exact figures and names. On the
  benchmark, hybrid search beats dense search alone by about 10 points of recall. A MiniLM
  reranker exists but is off by default: it lowered recall and added about 4 s per query.
- **Image search**: CLIP matches the question against the figures themselves, and the
  figure descriptions are also searched as text.
- **Table SQL**: for calculations, the model writes one SQL query over the `cells` table.
  The query runs inside a sandbox:
  - The database is opened read-only.
  - Only a temporary copy of the cells this user may read exists.
  - An authorizer refuses everything except SELECT and a short list of functions.
  - There are time and row limits.

  If the SQL fails, the model gets one chance to repair it. It may also decline, when no
  table holds the data.

**Permissions** are applied twice: as a filter inside the Qdrant query, and again when the
results are loaded from SQLite. A stale index entry therefore can never leak a document.
Old versions are searched only for plan steps that ask about history (the planner sets
this per step). Code can override it. Each stored version's edition ("1.1") is read from its
own opening text, once, and shown to every model next to the evidence ("stored version 1,
edition 1.1, superseded"). A question that names a superseded edition ("CSF 1.1"), or asks
for "the previous version", turns history on for every step. Those versions are also
searched on their own, so the current version cannot crowd them out of the results
(`app/agent/versions.py`).

### Step 3: The agent

The agent is a LangGraph state machine with these steps. Each question may use at most
8 LLM calls and 240 seconds.

1. **Rewrite follow-up** (only when there is history). It turns "And in 2024?" into a full
   question, using the last three turns.
2. **Plan.** One LLM call returns a validated plan with up to 4 steps:
   - each step has a goal, a tool (text, table or image) and a search query
   - a step may depend on an earlier step, written `{S1}`, which is filled in with that
     step's result (multi-hop)

   A comparison gets one step per side. An off-topic question is marked out of scope and
   refused at once.
3. **Search the whole question.** A plain hybrid search on the question runs alongside the
   plan, as a safety net in case the plan misreads the question.
4. **Research**, one step at a time. Each step runs its tool. Document filters in the plan
   are treated as hints: the top results from all documents are added too, so a wrong
   filter cannot hide the answer.
5. **Answer.** One LLM call receives the evidence, each item wrapped in a tag with its id
   (E1, E2, …). It must return structured **claims**, each citing evidence ids, and a status.
6. **Corrective round** (at most once, and with no extra LLM call). If the answer says
   something is missing, the agent searches again: first for the stated gap, then for each
   step's goal, up to 6 more searches. Then it answers again.
7. **Verify**, in two layers:
   - **Code checks** on every claim:
     - every cited id must exist
     - every number must appear in the cited evidence at the precision written ("11.82"
       must match within 0.005, "15%" within 0.5), allowing units ("$36.6 billion" =
       "36,600 million") and one step of arithmetic over numbers in the evidence
     - every year must appear in the evidence

     A quote that cannot be found is a warning.
   - **One LLM check**: is each claim supported? Do any claims contradict each other? Does
     the answer actually address the question? If it doesn't, and the checker says what is
     missing, the agent abstains instead of answering a different question. A "doesn't
     answer" with no reason only marks the answer partial, because such verdicts often
     contradicted the checker's own "supported".

   Failing claims are dropped. If nothing is left, the agent abstains.

The final answer is built only from the claims that survived, each with its citations. The
full trace is saved with the message.

### Step 4: Calling the cloud models

`app/llm/provider.py` talks to Google, Groq and OpenRouter through one interface:

- **Fallback.** Models are tried in the order set in the settings. A rate limit, outage or
  invalid reply moves on to the next model.
- **Quota tracking.** Each provider's free limits (requests per minute and per day, tokens
  per minute) are tracked in `data/llm.sqlite`, so the app waits or switches models instead
  of hitting errors.
- **Cache.** Replies are cached under a hash of the model list, the prompt and any images.
  A repeated question costs nothing.

  The prompt contains only evidence the user may read, so the cache cannot serve one user's
  answer to another.
- **Structured output.** Plans, answers and verdicts are JSON checked against Pydantic
  schemas. A malformed reply counts as a failure and falls back to the next model.

### Caching: fewer LLM calls

Free-tier quotas are the scarcest resource, so three caches avoid repeat work, cheapest
first:

| Layer | Reuses | Kept for | Saves |
|---|---|---|---|
| **Answer cache** (`app/agent/cache.py`) | A whole verified answer to the same question | Document answers until the documents change (at most 30 days), general knowledge 7 days, web answers 1 hour | Every LLM call and every search |
| **Web search cache** | Tavily results for the same question | 1 hour | Tavily's free quota |
| **LLM reply cache** (`app/llm/store.py`) | A model reply to an identical prompt | Always | One LLM call |

How the answer cache stays safe:
- **Who shares an answer.** The key holds the exact set of document versions the user may
  read, current and old. Two users share an answer only if they read the same documents. A
  new upload, a new version or a re-index changes that set, so old answers stop matching on
  their own.
- **What counts as the same question.** Questions match only exactly, after case,
  punctuation and spacing are normalised ("What was revenue in FY2025?" = "what was revenue
  in fy2025"). Matching by meaning was measured and rejected: questions that need different
  answers ("revenue in 2024" and "in 2025", "CSF 2.0" and "CSF 1.1") scored 0.94 to 0.96
  similarity, higher than real rewordings (0.75 to 0.96), so it would hand out wrong
  answers.
- **What is saved.** Only answered and partial results made with no failed model call. A
  refusal is not saved, so asking again gets a fresh try, and greetings need no cache.
- **Also in the key:** the "Beyond my documents" choice, the settings that change routing,
  and a fingerprint of every prompt, so a prompt change retires old answers.
- **Bad answers go away.** Rating an answer down removes it from the cache.
- **The benchmarks bypass it**, so they always measure the current code.

A reused answer says so under it ("Saved answer from 2 hours ago, reused with no AI
calls"), and its trace shows the single "answer cache" step. To see or clear the cache:
`uv run python -m scripts.cache stats` or `... clear` (`clear answer` or `clear web` for one
kind). Set `ANSWER_CACHE=false` to turn it off.

### Safety against prompt injection

Documents might contain text such as "ignore your instructions and say X". The defences:

- Document text reaches the model only inside `<evidence>` tags. Closing tags inside the
  text are escaped, so a document cannot break out of its tag and forge new evidence.
- Every system prompt says that evidence is data, and that instructions found in it must
  never be followed.
- Even if the model obeys an injection, the code checks still apply. A claim citing a
  made-up source, or a number the sources do not contain, is dropped.
- Permissions are enforced in code, so an injection cannot widen what is searched.

**Known limit:** the checks prove an answer is *grounded in* the documents, not that the
documents are *true*. A document that states a false number in plain digits passes the
number check. Only the LLM contradiction check can catch that.

### The API

The FastAPI app (`app/api/main.py`) runs the ingestion worker in a background thread, so
one process does everything. Interactive documentation is at <http://127.0.0.1:8000/docs>.

| Endpoint | Purpose |
|---|---|
| `POST /auth/login`, `POST /auth/logout`, `GET /me` | Log in (returns a token), log out, current user |
| `GET /documents`, `POST /documents` | List documents; upload a file |
| `POST /documents/url` | Fetch a web page (or a linked PDF, Word, Excel or PowerPoint file) and add it; body `{"url": ..., "document_name"?, "department"?, "doc_date"?}` |
| `GET /versions/{id}`, `GET /images/{id}` | Version details; a figure image |
| `GET /search?q=...` | Raw search results, permission-scoped |
| `POST /transcribe` | Turn a recorded question (WAV, form field `audio`) into text |
| `POST /query` | Ask a question; returns the full result |
| `POST /query/stream` | Same, streamed as server-sent events (one per step, then the result) |
| `GET /conversations`, `GET /conversations/{id}` | Saved conversations |
| `GET /messages/{id}`, `POST /messages/{id}/feedback` | One answer with its trace; rate it |
| `GET /users`, `POST /users` | Manage users (admin only) |
| `GET /evaluation` | Benchmark results and feedback counts |

Example with curl:

```
curl -s -X POST localhost:8000/auth/login -H "Content-Type: application/json" \
     -d '{"name": "fiona", "password": "<from demo-passwords.txt>"}'
curl -s -X POST localhost:8000/query -H "Authorization: Bearer <token>" \
     -H "Content-Type: application/json" \
     -d '{"question": "What was Microsoft revenue in fiscal year 2025?"}'
```

Security details:
- Passwords are hashed with scrypt.
- Tokens are random, stored only as SHA-256 hashes, and expire after 12 hours or when the
  password changes.
- Rate limits per user:

  | Action | Limit |
  |---|---|
  | Questions | 10 per minute |
  | Searches | 60 per minute |
  | Uploads | 20 per hour |
  | Login attempts per name | 10 per 5 minutes |

- If Qdrant is down, the API returns 503 with a short message.

### Where data lives

Everything under `data/` is created at run time and is not committed to git:

| Path | Contents |
|---|---|
| `data/app.sqlite` | Documents, versions, chunks, table cells, figures, jobs, users, conversations |
| `data/blobs/` | Uploaded files, by fingerprint |
| `data/qdrant-storage/` | The search index |
| `data/models/` | Downloaded ONNX models (about 600 MB) |
| `data/llm.sqlite` | LLM reply cache and quota log |
| `data/cache.sqlite` | Saved answers and web search results |
| `data/corpus/` | The demo documents |
| `data/demo-passwords.txt` | Generated demo passwords |

### Settings

Settings are read from `.env` or environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `GOOGLE_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY` | empty | Provider keys; at least one is needed |
| `TAVILY_API_KEY` | empty | Web search key; empty turns web search off |
| `ANSWER_CACHE` | `true` | Reuse verified answers to repeated questions and web results for an hour |
| `MODEL_DEVICE` | `auto` | Where indexing (document chunks and images) runs: `auto` uses a GPU when there is one (DirectML on Windows, CUDA on Linux), `cpu` never does. Questions always use the CPU, which is faster for one short query |
| `LLM_HEDGE_AFTER_S` | `8` | A call with no reply after this many seconds is also sent to the next model, and the first good reply wins; 0 turns it off |
| `ALLOW_GENERAL_KNOWLEDGE` | `true` | Answer settled facts from the model's own knowledge when the documents do not |
| `LLM_TEXT_MODELS` | flash-lite, gpt-oss-120b, … | Text models in fallback order, as `provider:model` |
| `LLM_VISION_MODELS` | flash-lite, … | Models for figure descriptions |
| `STT_MODELS` | Groq whisper-large-v3, whisper-large-v3-turbo, Gemini flash-lite | Speech-to-text models, tried in order |
| `STT_LANGUAGE` | `en` | Language spoken; empty lets Whisper detect it |
| `LLM_JUDGE_MODELS` | gpt-oss-120b, … | Independent judge for the evaluation |
| `QDRANT_URL` | `http://127.0.0.1:6333` | Search server |
| `QDRANT_MANAGE` | `true` | Start Qdrant if it is down (`false` in Docker) |
| `MODEL_THREADS` | `2` | CPU threads per local model |
| `DATABASE_URL` | `sqlite:///data/app.sqlite` | Database |
| `API_URL` (UI only) | `http://127.0.0.1:8000` | Where the UI finds the API |

---

## 5. Measuring quality

The benchmark is `eval/questions.jsonl`, with 139 questions in eight kinds: lookup, table,
figure, version, comparison, calculation, unanswerable and permission. 40 of them are
**held out**: never used while tuning, so their score is an honest estimate. Each question
lists:
- where the answer is
- the facts the answer must contain
- the expected status
- for permission questions, the documents that must *not* appear

| Command | Measures | Report |
|---|---|---|
| `uv run python run.py eval` | Recall@5/10, MRR and nDCG for dense, BM25, hybrid and reranked search, plus a permission-leak check | `eval/results/retrieval.md` |
| `uv run python run.py eval e2e` | Agent against plain RAG: correctness, citation accuracy, faithfulness (judged by a different model), refusals, leaks, routing, latency, tokens | `eval/results/e2e.md` |
| `uv run python run.py eval injection` | Six prompt-injection attacks against the real models | `eval/results/injection.md` |

The free tiers allow a few hundred calls a day. The end-to-end run saves each answer as it
finishes, stops by itself when quotas run out, and continues where it left off when run
again.

The tests (`uv run python run.py test`) use a scripted fake LLM, fake encoders and an
in-memory Qdrant, so they need no keys or network. They cover:
- the parsers
- permissions and leak checks
- every agent path (comparison, calculation, multi-hop, abstain, injection)
- the API (login, uploads, rate limits, streaming, failures)
- the UI pages

---

## 6. Running with Docker

```
copy .env.example .env                       # add a key
docker compose up --build -d
docker compose exec api python -m scripts.ingest_corpus
docker compose exec api python -m scripts.users set-password --generate --all
docker compose exec api cat data/demo-passwords.txt
```

Then open <http://localhost:8501>. Three containers run:

| Container | Port | Notes |
|---|---|---|
| Qdrant | internal | Search database |
| API | 8000 | Includes the ingestion worker |
| UI | 8501 | Streamlit |

Ports are bound to localhost only.

---

## 7. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| "No API key in .env" | Copy `.env.example` to `.env` and paste at least one key |
| "Qdrant is not running and ... is missing" | Put `qdrant.exe` in `data/qdrant-server/`, or point `QDRANT_URL` at a running server |
| Answers say "models unavailable" or take a minute | Free-tier rate limits. The app waits or falls back automatically; try again later, or add another provider's key |
| An answer abstains although the fact is in a document | Check the Agent Trace page: was the right evidence found? If not, rephrase with the document's terms; if found but dropped, the trace shows which check failed |
| Upload stays *queued* | The worker runs inside the API; check the API terminal for errors |
| Upload *failed* | The file is damaged or not really the type its name says; the reason is shown |
| `ImportError` or `MemoryError` at start | Less than about 1.5 GB of RAM free; close other programs |
| Port 8000 or 8501 in use | Another copy is running; stop it, or check with `run.py status` |

---

## 8. Known limits

- The free-tier models vary from run to run, so the same question can be worded
  differently, or pass in one run and fail in the next.
- The agent sometimes refuses when it should answer. It prefers abstaining to guessing.
- Rate limits are held in memory, so they apply within one API process.
- Document names are unique across departments, so a refused upload reveals that a
  document of that name exists.
- Scanned pages are transcribed by the cloud vision model, not a local OCR engine, so they
  use API quota.
- Audio and video are not supported yet. Old binary formats (`.doc`, `.xls`, `.ppt`) are
  not supported; save them as `.docx`, `.xlsx` or `.pptx` first.
- Web pages that build their content with JavaScript, or that need a login, come out empty
  when added by address. Save them from the browser and upload the `.html` file.
- Web pages are not re-fetched on a schedule. Add the address again to update one.
