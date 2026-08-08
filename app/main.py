"""
Zara-style AI Recruiter scoring service -- entrypoint.

Run locally:
    uvicorn app.main:app --reload

Then visit http://127.0.0.1:8000/docs for interactive OpenAPI docs.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import get_settings
from app.database import init_db
from app.llm import build_llm_client
from app.rag import FAQ_SEED, FaqIndex
from app.routers import candidates, interviews, jobs, query, scoring


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    await init_db()
    # Built once at startup and reused across requests -- avoids
    # re-instantiating an HTTP client (and losing connection pooling)
    # on every call.
    app.state.llm_client = build_llm_client(settings)
    # The FAQ TF-IDF index is also built once at startup rather than
    # per-request -- vectorizing the (small, static) FAQ corpus is
    # cheap, but there's no reason to redo it on every query.
    app.state.faq_index = FaqIndex(FAQ_SEED)
    yield


app = FastAPI(
    title="Zara Scoring Service (demo)",
    description=(
        "A small, self-contained prototype of core pieces behind an AI recruiter "
        "agent: async FastAPI, SQLAlchemy + Postgres/SQLite, bounded-concurrency "
        "LLM scoring, two-pass chain-of-thought interview feedback generation, and "
        "threshold-gated RAG candidate query resolution."
    ),
    version="0.2.0",
    lifespan=lifespan,
)

app.include_router(jobs.router)
app.include_router(candidates.router)
app.include_router(scoring.router)
app.include_router(interviews.router)
app.include_router(query.router)


@app.get("/health", tags=["meta"])
async def health() -> dict[str, str]:
    return {"status": "ok"}
