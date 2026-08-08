"""
Batch scoring orchestration.

This is the piece worth reading closely: it fans a batch of candidates
out to concurrent LLM calls, bounded by a semaphore so we don't hammer
the provider (or exhaust our own connection pool) when someone scores
50 candidates against a job at once. Each candidate's failure is
isolated -- one bad resume or a transient API error doesn't take down
the whole batch.
"""
from __future__ import annotations

import asyncio
import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.llm import LLMClient
from app.models import Candidate, Job, ScoringResult, ScoringStatus

logger = logging.getLogger("zara.scoring")


async def _score_one(
    *,
    job: Job,
    candidate: Candidate,
    llm_client: LLMClient,
    semaphore: asyncio.Semaphore,
) -> ScoringResult:
    async with semaphore:
        result = ScoringResult(job_id=job.id, candidate_id=candidate.id)
        try:
            outcome = await llm_client.score_candidate(
                job_description=f"{job.title}\n{job.description}\n"
                f"Must-have skills: {job.must_have_skills}",
                resume_text=candidate.resume_text,
            )
            result.status = ScoringStatus.scored
            result.score = outcome.score
            result.rationale = outcome.rationale
            result.red_flags = ",".join(outcome.red_flags)
        except Exception as exc:  # noqa: BLE001 -- isolate per-candidate failures deliberately
            logger.warning(
                "Scoring failed for candidate=%s job=%s: %s", candidate.id, job.id, exc
            )
            result.status = ScoringStatus.failed
            result.error_message = str(exc)
        return result


async def score_candidates_for_job(
    db: AsyncSession,
    *,
    job_id: str,
    candidate_ids: list[str],
    llm_client: LLMClient,
    max_concurrency: int,
) -> list[ScoringResult]:
    job = await db.get(Job, job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")

    candidates_result = await db.execute(
        select(Candidate).where(Candidate.id.in_(candidate_ids))
    )
    candidates = candidates_result.scalars().all()

    found_ids = {c.id for c in candidates}
    missing = set(candidate_ids) - found_ids
    if missing:
        raise ValueError(f"Candidate id(s) not found: {sorted(missing)}")

    semaphore = asyncio.Semaphore(max_concurrency)
    tasks = [
        _score_one(job=job, candidate=c, llm_client=llm_client, semaphore=semaphore)
        for c in candidates
    ]
    # gather (not TaskGroup) so one candidate's exception doesn't cancel
    # its siblings -- failures are already caught+recorded in _score_one,
    # this is defense in depth.
    results = await asyncio.gather(*tasks)

    db.add_all(results)
    await db.commit()
    for r in results:
        await db.refresh(r)

    return list(results)
