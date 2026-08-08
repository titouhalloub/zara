from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import Candidate
from app.schemas import CandidateCreate, CandidateOut

router = APIRouter(prefix="/candidates", tags=["candidates"])


@router.post("", response_model=CandidateOut, status_code=201)
async def create_candidate(
    payload: CandidateCreate, db: AsyncSession = Depends(get_db)
) -> CandidateOut:
    candidate = Candidate(
        full_name=payload.full_name,
        email=payload.email,
        resume_text=payload.resume_text,
    )
    db.add(candidate)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(status_code=409, detail="A candidate with this email already exists")
    await db.refresh(candidate)
    return CandidateOut.model_validate(candidate)


@router.get("/{candidate_id}", response_model=CandidateOut)
async def get_candidate(candidate_id: str, db: AsyncSession = Depends(get_db)) -> CandidateOut:
    candidate = await db.get(Candidate, candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Candidate not found")
    return CandidateOut.model_validate(candidate)


@router.get("", response_model=list[CandidateOut])
async def list_candidates(db: AsyncSession = Depends(get_db)) -> list[CandidateOut]:
    result = await db.execute(select(Candidate).order_by(Candidate.created_at.desc()))
    return [CandidateOut.model_validate(c) for c in result.scalars().all()]
