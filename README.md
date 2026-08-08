# Zara-style Candidate Scoring & Feedback Service (demo)

[![CI](https://github.com/reda-halloub/zara-scoring-service/actions/workflows/ci.yml/badge.svg)](https://github.com/reda-halloub/zara-scoring-service/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A small, self-contained prototype of three pieces from micro1's published
architecture for Zara ("Zara: An LLM-based Candidate Interview Feedback
System", Yazdani, Mahajan, Ansari — micro1, 2025/2026,
[arXiv:2507.02869](https://arxiv.org/abs/2507.02869)):

1. **Candidate/job fit scoring** — batch-scored concurrently against a job.
2. **Two-pass chain-of-thought interview feedback** — the paper describes
   analyzing a transcript for strengths/gaps, then a reflective pass that
   rewrites the draft into constructive, candidate-facing language. This
   demo implements that same two-call shape (`app/feedback.py`), with its
   own prompt wording rather than the paper's.
3. **Threshold-gated RAG candidate query resolution** — the paper embeds
   incoming questions, compares them to a precompiled FAQ set via cosine
   similarity, and only auto-answers above a confidence threshold. This
   demo implements that same pipeline shape (`app/rag.py`,
   `app/embeddings.py`).

This is **not** a claim to know micro1's actual Zara codebase, prompts, or
infrastructure (they use GPT-4o, LangChain, and ChromaDB; this demo uses
Anthropic's API and a local implementation, described below). It's a
demonstration that I read their published architecture and can implement
the same *shape* of system myself — plus the async FastAPI, concurrency,
and SQL data modeling called out directly in the job posting.

## Why it's built this way

- **Async all the way down.** FastAPI + SQLAlchemy 2.0's async ORM +
  `httpx.AsyncClient` for the LLM call. Nothing blocks the event loop.
- **Bounded concurrency, not naive fan-out.** `POST /score/batch` scores
  multiple candidates against a job at once using `asyncio.gather` behind
  an `asyncio.Semaphore` (`app/scoring.py`). This caps concurrent LLM calls
  so a batch of 50 candidates doesn't open 50 simultaneous connections to
  the provider or exhaust the pool — a real constraint in production, not
  a toy example.
- **Per-candidate failure isolation.** One candidate's malformed resume or
  a transient LLM error is caught and recorded as `status: failed` on that
  row — it doesn't cancel the rest of the batch.
- **LLM provider behind an interface.** `app/llm.py` defines an `LLMClient`
  protocol. `AnthropicLLMClient` calls the real Messages API and asks for
  strict JSON output (parsed, not regex-scraped). If no API key is set,
  `HeuristicLLMClient` — a deterministic keyword-overlap scorer — takes
  over automatically, so the entire pipeline (routing, persistence,
  concurrency, error handling) is exercisable and testable with zero
  credentials.
- **DB-portable by design.** `DATABASE_URL` controls everything. Defaults
  to local SQLite for a zero-setup demo; swapping in
  `postgresql+asyncpg://...` for production requires no code changes,
  only the connection string and `asyncpg` in requirements.
- **Real tests, not smoke tests.** `tests/test_api.py` runs the actual
  FastAPI app over ASGI and asserts on *behavior* — e.g. that a resume
  which actually matches the job scores higher than one that doesn't, or
  that an unrelated question genuinely gets rejected by the RAG confidence
  gate — not just that endpoints return 200.
- **Two-pass feedback generation, not one prompt doing two jobs.** A first
  pass drafts blunt, internal-only strengths/gaps from the transcript; a
  second pass rewrites that draft into encouraging, candidate-facing
  language. Separating "what happened" from "how do we phrase it kindly"
  keeps each judgment independently reviewable and tunable.
- **RAG that's allowed to say nothing.** `resolve_query` in `app/rag.py`
  only returns an automated answer above a similarity threshold; below it,
  the response is `resolved: false` rather than a guess. That's the actual
  design point in the paper too — auto-answering everything is worse than
  escalating uncertain questions to a human.
- **Local TF-IDF instead of a real embedding model + vector DB.** The
  paper's RAG layer uses OpenAI embeddings and ChromaDB. This demo
  implements the same pipeline shape — embed, compare via cosine
  similarity, threshold-gate — with a small dependency-free TF-IDF index
  (`app/embeddings.py`) instead, so the whole thing runs offline with zero
  infrastructure. Swapping in real embeddings later means replacing that
  one module; nothing else in `app/rag.py` would need to change.

## What I deliberately left out

Being upfront about scope, since overclaiming what a demo does is worse
than a smaller honest one:

- No auth/authz — a real service would need this before anything else.
- No Alembic migrations — `create_all` on startup, noted inline in
  `database.py` as a demo simplification.
- No rate limiting, retries/backoff on the LLM call, or caching.
- No pagination on list endpoints.
- The heuristic fallback scorer is a stand-in for offline testing, not a
  serious scoring method — it exists so the pipeline runs without an API
  key, not as an alternative to a real LLM judgment.

## Architecture

```mermaid
flowchart LR
    Client -->|POST /jobs| API[FastAPI app]
    Client -->|POST /candidates| API
    Client -->|POST /score/batch| API
    API --> DB[(Postgres / SQLite)]
    API -->|bounded concurrent calls| LLM[LLM Client]
    LLM -->|real| Anthropic[Anthropic Messages API]
    LLM -->|no API key| Heuristic[Offline heuristic scorer]
    API -->|GET /jobs/id/leaderboard| Client
```

## Running it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000/docs for interactive OpenAPI docs.

To use a real Anthropic model instead of the offline fallback, copy
`.env.example` to `.env` and set `ANTHROPIC_API_KEY`.

### Docker

```bash
docker build -t zara-demo .
docker run -p 8000:8000 --env-file .env zara-demo
```

### Tests

```bash
pip install -r requirements.txt
pytest -v
```

## Example flow

```bash
# Create a job
curl -X POST localhost:8000/jobs -H "Content-Type: application/json" -d '{
  "title": "Fullstack Developer",
  "description": "Python FastAPI backend, React/TypeScript frontend, AWS, Postgres.",
  "must_have_skills": ["python", "react", "typescript", "aws", "postgresql"]
}'

# Add candidates
curl -X POST localhost:8000/candidates -H "Content-Type: application/json" -d '{
  "full_name": "Jane Doe",
  "email": "jane@example.com",
  "resume_text": "Built production APIs in FastAPI, React/TypeScript frontends, deployed on AWS..."
}'

# Score them concurrently against the job
curl -X POST localhost:8000/score/batch -H "Content-Type: application/json" -d '{
  "job_id": "<job-id>",
  "candidate_ids": ["<candidate-id-1>", "<candidate-id-2>"]
}'

# View ranked results
curl localhost:8000/jobs/<job-id>/leaderboard

# Submit an interview transcript, then generate structured feedback
curl -X POST localhost:8000/interviews -H "Content-Type: application/json" -d '{
  "candidate_id": "<candidate-id>",
  "job_id": "<job-id>",
  "transcript_text": "Interviewer: ... Candidate: ..."
}'
curl -X POST localhost:8000/interviews/<interview-id>/feedback

# Ask a candidate-support question (RAG, threshold-gated)
curl -X POST localhost:8000/candidate-queries -H "Content-Type: application/json" -d '{
  "question": "Will I get feedback if I am not selected?"
}'
```

## Project layout

```
app/
  main.py          # FastAPI app, lifespan (DB init, LLM client, FAQ index setup)
  config.py        # env-driven settings
  database.py      # async SQLAlchemy engine/session
  models.py        # Job, Candidate, ScoringResult, InterviewTranscript, FeedbackReport
  schemas.py       # Pydantic request/response contracts
  llm.py           # LLM client interface + Anthropic/heuristic implementations
  scoring.py       # bounded-concurrency batch scoring orchestration
  feedback.py      # two-pass chain-of-thought interview feedback generation
  rag.py           # threshold-gated FAQ query resolution
  embeddings.py    # dependency-free local TF-IDF + cosine similarity
  routers/
    jobs.py
    candidates.py
    scoring.py
    interviews.py  # transcript submission + feedback generation
    query.py        # candidate-facing RAG query endpoint
tests/
  test_api.py      # end-to-end async API tests, no network required
```

## Mapping back to micro1's published results

The paper reports that Zara's automated query handling resolves roughly
three-quarters of candidate inquiries without human involvement, and that
its feedback flow produces a small set of strengths and improvement areas
per candidate through a draft-then-reflect prompting process. That's the
exact shape this demo reproduces at a small scale — the real resolution
rate depends entirely on how well the FAQ set covers actual questions and
where the confidence threshold is set, which is exactly the kind of tuning
a production system would need real usage data and dashboards to get right.
