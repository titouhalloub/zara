"""
Integration tests hitting the real FastAPI app over ASGI (no network,
no real LLM calls -- runs fully offline via the heuristic fallback).
"""
import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.fixture
async def client():
    # httpx's ASGITransport doesn't fire ASGI lifespan events on its own,
    # so we drive the app's lifespan context manually to get init_db()
    # and the LLM client built before each test.
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


async def test_health(client: AsyncClient):
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_create_job(client: AsyncClient):
    resp = await client.post(
        "/jobs",
        json={
            "title": "Fullstack Developer",
            "description": "Python FastAPI backend, React/Next.js frontend, AWS, Postgres.",
            "must_have_skills": ["python", "react", "fastapi", "postgresql"],
        },
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["title"] == "Fullstack Developer"
    assert "python" in body["must_have_skills"]


async def test_create_candidate(client: AsyncClient):
    resp = await client.post(
        "/candidates",
        json={
            "full_name": "Reda H.",
            "email": "reda.test@example.com",
            "resume_text": "Experienced with Python, FastAPI, async programming, "
            "PostgreSQL, and building production backend systems.",
        },
    )
    assert resp.status_code == 201
    assert resp.json()["full_name"] == "Reda H."


async def test_duplicate_candidate_email_rejected(client: AsyncClient):
    payload = {
        "full_name": "Dup",
        "email": "dup@example.com",
        "resume_text": "Some resume text about Python and SQL.",
    }
    first = await client.post("/candidates", json=payload)
    second = await client.post("/candidates", json=payload)
    assert first.status_code == 201
    assert second.status_code == 409


async def test_batch_scoring_end_to_end(client: AsyncClient):
    job_resp = await client.post(
        "/jobs",
        json={
            "title": "Fullstack Developer",
            "description": "Python FastAPI backend, React TypeScript frontend, "
            "AWS deployment, PostgreSQL data modeling, concurrency patterns.",
            "must_have_skills": ["python", "react", "typescript", "aws", "postgresql"],
        },
    )
    job_id = job_resp.json()["id"]

    strong = await client.post(
        "/candidates",
        json={
            "full_name": "Strong Match",
            "email": "strong@example.com",
            "resume_text": "Built production APIs in Python and FastAPI, React and "
            "TypeScript frontends, deployed on AWS, modeled data in PostgreSQL, "
            "implemented async concurrency patterns.",
        },
    )
    weak = await client.post(
        "/candidates",
        json={
            "full_name": "Weak Match",
            "email": "weak@example.com",
            "resume_text": "Experience in graphic design and Adobe Photoshop.",
        },
    )
    candidate_ids = [strong.json()["id"], weak.json()["id"]]

    score_resp = await client.post(
        "/score/batch",
        json={"job_id": job_id, "candidate_ids": candidate_ids},
    )
    assert score_resp.status_code == 200
    body = score_resp.json()
    assert body["submitted"] == 2
    results = {r["candidate_id"]: r for r in body["results"]}

    for cid in candidate_ids:
        assert results[cid]["status"] == "scored"
        assert 0 <= results[cid]["score"] <= 100

    # The strong-match resume should clearly outscore the weak one --
    # this is the actual behavioral assertion, not just "did it 200".
    assert results[strong.json()["id"]]["score"] > results[weak.json()["id"]]["score"]

    leaderboard_resp = await client.get(f"/jobs/{job_id}/leaderboard")
    assert leaderboard_resp.status_code == 200
    lb = leaderboard_resp.json()
    assert len(lb) == 2
    assert lb[0]["score"] >= lb[1]["score"]  # sorted descending


async def test_batch_score_unknown_job_returns_404(client: AsyncClient):
    resp = await client.post(
        "/score/batch",
        json={"job_id": "nonexistent", "candidate_ids": ["also-nonexistent"]},
    )
    assert resp.status_code == 404


async def test_batch_score_unknown_candidate_returns_404(client: AsyncClient):
    job_resp = await client.post(
        "/jobs", json={"title": "X", "description": "Y", "must_have_skills": []}
    )
    job_id = job_resp.json()["id"]
    resp = await client.post(
        "/score/batch",
        json={"job_id": job_id, "candidate_ids": ["nonexistent-candidate"]},
    )
    assert resp.status_code == 404


async def _make_job_and_candidate(client: AsyncClient) -> tuple[str, str]:
    job_resp = await client.post(
        "/jobs",
        json={
            "title": "Backend Engineer",
            "description": "Python, FastAPI, PostgreSQL.",
            "must_have_skills": ["python", "fastapi"],
        },
    )
    candidate_resp = await client.post(
        "/candidates",
        json={
            "full_name": "Interview Candidate",
            "email": "interviewee@example.com",
            "resume_text": "Python backend engineer with FastAPI experience.",
        },
    )
    return job_resp.json()["id"], candidate_resp.json()["id"]


async def test_interview_feedback_generation_offline(client: AsyncClient):
    job_id, candidate_id = await _make_job_and_candidate(client)

    transcript_resp = await client.post(
        "/interviews",
        json={
            "candidate_id": candidate_id,
            "job_id": job_id,
            "transcript_text": "Interviewer: Tell me about a FastAPI project you built.\n"
            "Candidate: I built an async API with background task queues and Postgres, "
            "handling roughly 500 requests per second under load testing.",
        },
    )
    assert transcript_resp.status_code == 201
    interview_id = transcript_resp.json()["id"]

    feedback_resp = await client.post(f"/interviews/{interview_id}/feedback")
    assert feedback_resp.status_code == 200
    body = feedback_resp.json()
    assert len(body["strengths"]) >= 1
    assert len(body["areas_for_improvement"]) >= 1
    assert body["interview_id"] == interview_id

    # Idempotent: calling again returns the same stored report rather
    # than regenerating (and re-billing an LLM call) every time.
    second_resp = await client.post(f"/interviews/{interview_id}/feedback")
    assert second_resp.status_code == 200
    assert second_resp.json()["id"] == body["id"]


async def test_interview_feedback_unknown_transcript_404(client: AsyncClient):
    resp = await client.post("/interviews/nonexistent-id/feedback")
    assert resp.status_code == 404


async def test_transcript_submission_validates_foreign_keys(client: AsyncClient):
    resp = await client.post(
        "/interviews",
        json={
            "candidate_id": "nonexistent",
            "job_id": "nonexistent",
            "transcript_text": "some text",
        },
    )
    assert resp.status_code == 404


async def test_candidate_query_high_confidence_match(client: AsyncClient):
    resp = await client.post(
        "/candidate-queries",
        json={"question": "How long does the hiring process take?"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["resolved"] is True
    assert body["matched_faq_id"] == "faq-timeline"
    assert body["answer"] is not None
    assert body["confidence"] > 0.35


async def test_candidate_query_low_confidence_not_resolved(client: AsyncClient):
    resp = await client.post(
        "/candidate-queries",
        json={"question": "What is the airspeed velocity of an unladen swallow?"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["resolved"] is False
    assert body["answer"] is None
