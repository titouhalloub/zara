from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.database import get_db
from app.models import ScoringResult
from app.schemas import BatchScoreRequest, BatchScoreResponse, ScoringResultOut
from app.scoring import score_candidates_for_job

router = APIRouter(tags=["scoring"])


def _to_out(r: ScoringResult) -> ScoringResultOut:
    return ScoringResultOut(
        id=r.id,
        job_id=r.job_id,
        candidate_id=r.candidate_id,
        status=r.status,
        score=r.score,
        rationale=r.rationale,
        red_flags=[f for f in (r.red_flags or "").split(",") if f],
        error_message=r.error_message,
        created_at=r.created_at,
    )


@router.post("/score/batch", response_model=BatchScoreResponse)
async def batch_score(
    payload: BatchScoreRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> BatchScoreResponse:
    settings = get_settings()
    llm_client = request.app.state.llm_client
    try:
        results = await score_candidates_for_job(
            db,
            job_id=payload.job_id,
            candidate_ids=payload.candidate_ids,
            llm_client=llm_client,
            max_concurrency=settings.max_concurrent_llm_calls,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return BatchScoreResponse(
        job_id=payload.job_id,
        submitted=len(payload.candidate_ids),
        results=[_to_out(r) for r in results],
    )


@router.get("/jobs/{job_id}/leaderboard", response_model=list[ScoringResultOut])
async def leaderboard(job_id: str, db: AsyncSession = Depends(get_db)) -> list[ScoringResultOut]:
    result = await db.execute(
        select(ScoringResult)
        .where(ScoringResult.job_id == job_id)
        .order_by(ScoringResult.score.desc().nulls_last())
    )
    return [_to_out(r) for r in result.scalars().all()]
