from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import Job
from app.schemas import JobCreate, JobOut

router = APIRouter(prefix="/jobs", tags=["jobs"])


def _to_out(job: Job) -> JobOut:
    return JobOut(
        id=job.id,
        title=job.title,
        description=job.description,
        must_have_skills=[s for s in job.must_have_skills.split(",") if s],
        created_at=job.created_at,
    )


@router.post("", response_model=JobOut, status_code=201)
async def create_job(payload: JobCreate, db: AsyncSession = Depends(get_db)) -> JobOut:
    job = Job(
        title=payload.title,
        description=payload.description,
        must_have_skills=",".join(payload.must_have_skills),
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)
    return _to_out(job)


@router.get("/{job_id}", response_model=JobOut)
async def get_job(job_id: str, db: AsyncSession = Depends(get_db)) -> JobOut:
    job = await db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return _to_out(job)


@router.get("", response_model=list[JobOut])
async def list_jobs(db: AsyncSession = Depends(get_db)) -> list[JobOut]:
    result = await db.execute(select(Job).order_by(Job.created_at.desc()))
    return [_to_out(j) for j in result.scalars().all()]
