# Interview Notes: Agentic Multimodal RAG

## One-line pitch
An enterprise knowledge assistant. You upload documents, ask a question by typing or speaking, and get an answer in which **every statement cites its source**. Each citation is **checked in code** before the answer is shown. When the evidence is weak, it says "I don't know" instead of guessing.

## What it does
- **Reads many formats:** PDF, Word, Excel, PowerPoint and web pages. It also handles tables, charts and figures.
- **Hybrid search:** combines meaning (vectors) with exact keywords (BM25). It can also find images from a text query.
- **Agent:** plans the question, searches step by step, answers, then verifies the answer.
- **Permissions:** each department sees only its own documents. This is enforced in every search, not by the LLM.
- **Version history:** answers questions like "what changed between v1 and v2?"
- **Smart routing:**
  - greetings get a direct reply, with no search
  - document questions go to RAG
  - settled facts come from the model's general knowledge
  - current facts come from a web search (Tavily)
- **Voice input** through Whisper.
- **Caching:** a repeated question is answered with 0 LLM calls.
- **Full trace** for every answer: plan, searches, LLM calls, tokens and time.
- **Small footprint:** runs on a **6 GB laptop**; a GPU is optional and speeds up indexing.

## How it works
```
Question → greeting? → rewrite follow-up → cache hit? → PLAN → RESEARCH → ANSWER → VERIFY → reply
                                                                                   ↓ nothing verified
                                                                general knowledge → web search
```
1. **Ingest:** documents are parsed and split into chunks. Tables are stored cell by cell in SQLite so calculations are exact. A vision model writes a caption for each figure. Everything is embedded into Qdrant.
2. **Plan:** one LLM call produces a plan of up to 4 steps. Each step uses one tool:
   - text search
   - table SQL
   - image search
3. **Research:** each step runs its search. Table questions run a **read-only, sandboxed SQL** query.
4. **Answer:** the LLM returns claims, each citing evidence ids (E1, E2, …).
5. **Verify:**
   - **Code checks:** every cited id must exist, and every number and year must appear in the cited evidence. One step of maths is allowed.
   - **LLM check:** a second LLM call judges whether the evidence supports each claim.
   - **Result:** claims that fail are dropped. If none survive, it abstains.

## Tech stack
| Layer | Used |
|---|---|
| Backend | Python 3.11, FastAPI (streaming with server-sent events), Pydantic |
| Agent | LangGraph (state machine) |
| UI | Streamlit |
| Storage | Qdrant (vectors), SQLite with SQLAlchemy (metadata, tables, users) |
| Local models | fastembed (ONNX on CPU, no PyTorch) |
| DevOps | Docker Compose, GitHub Actions CI, ruff, pytest (247 tests) |

## Models used
| Job | Model |
|---|---|
| Text embeddings | BAAI bge-small-en-v1.5 (local) |
| Keyword search | BM25 sparse vectors (local) |
| Image search | CLIP ViT-B/32 (local) |
| Reasoning (plan, answer, verify) | Gemini 3.1 Flash-Lite, falling back to GPT-OSS-120B (Groq), then OpenRouter |
| Figure captions | Gemini 3.1 Flash-Lite (vision) |
| Speech to text | Whisper Large v3 (Groq) |
| Web search | Tavily API |
| Evaluation judge | GPT-OSS-120B, a different model from the one that answers |

All cloud models are **free tier**. A fallback chain tracks each provider's quota and switches automatically when one runs out.

## Results (measured)
| | Agent | Plain RAG |
|---|---|---|
| Correct (40 held-out questions) | **85.0%** (37/40 in an earlier run) | 80.0% |
| Citation accuracy | 100% | 100% |
| Permission leaks | 0 | 0 |
| LLM calls per question | about 3 | 1 |

- **Speed:** the agent's median answer takes 8.2 s, and hedging cut the average from 36.9 s to 10.8 s.
- **Retrieval:** hybrid search reaches **87% recall@10** on 121 labelled questions.
- **Security:** **6 of 6** prompt-injection attacks had no effect on the answer.

## Design decisions worth mentioning
- **Fewer LLM calls, more code:** 4 LLM steps instead of 9 agents. Search, fusion and maths are plain code, which is cheaper, faster and more reliable.
- **SQL over tables:** LLMs are unreliable at arithmetic over table text, so tables are stored as cells and queried with SQL.
- **Measured before choosing:**
  - **Reranker:** it lowered recall and added about 4 s per query, so it's off by default.
  - **Semantic cache:** rejected. "Revenue 2024" and "revenue 2025" scored as more similar than real paraphrases, so only exact matches are reused.
- **Security from day one:**
  - permission filter inside every query
  - SSRF protection when adding web pages
  - SQL sandbox
  - document text treated as data, never as instructions
- **Honest by design:** it would rather abstain than give an unverified answer.

## Known limits
- **Free-tier limits:** quotas cap usage at a few hundred LLM calls a day, and model quality varies from run to run.
- **Grounding, not truth:** the checks prove an answer comes from the documents, not that the documents are correct.
