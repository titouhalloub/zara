import json

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.feedback import generate_feedback
from app.models import Candidate, FeedbackReport, InterviewTranscript, Job
from app.schemas import (
    FeedbackItemOut,
    FeedbackReportOut,
    InterviewTranscriptCreate,
    InterviewTranscriptOut,
)

router = APIRouter(prefix="/interviews", tags=["interviews"])


def _report_to_out(report: FeedbackReport) -> FeedbackReportOut:
    return FeedbackReportOut(
        id=report.id,
        interview_id=report.interview_id,
        strengths=[FeedbackItemOut(**item) for item in json.loads(report.strengths_json)],
        areas_for_improvement=[
            FeedbackItemOut(**item) for item in json.loads(report.areas_for_improvement_json)
        ],
        created_at=report.created_at,
    )


@router.post("", response_model=InterviewTranscriptOut, status_code=201)
async def submit_transcript(
    payload: InterviewTranscriptCreate, db: AsyncSession = Depends(get_db)
) -> InterviewTranscriptOut:
    if await db.get(Candidate, payload.candidate_id) is None:
        raise HTTPException(status_code=404, detail="Candidate not found")
    if await db.get(Job, payload.job_id) is None:
        raise HTTPException(status_code=404, detail="Job not found")

    interview = InterviewTranscript(
        candidate_id=payload.candidate_id,
        job_id=payload.job_id,
        transcript_text=payload.transcript_text,
    )
    db.add(interview)
    await db.commit()
    await db.refresh(interview)
    return InterviewTranscriptOut.model_validate(interview)


@router.post("/{interview_id}/feedback", response_model=FeedbackReportOut)
async def generate_interview_feedback(
    interview_id: str, request: Request, db: AsyncSession = Depends(get_db)
) -> FeedbackReportOut:
    interview = await db.get(InterviewTranscript, interview_id)
    if interview is None:
        raise HTTPException(status_code=404, detail="Interview transcript not found")

    existing = await db.execute(
        select(FeedbackReport).where(FeedbackReport.interview_id == interview_id)
    )
    if (report := existing.scalar_one_or_none()) is not None:
        return _report_to_out(report)

    llm_client = request.app.state.llm_client
    result = await generate_feedback(interview.transcript_text, llm_client=llm_client)

    report = FeedbackReport(
        interview_id=interview.id,
        strengths_json=json.dumps([item.__dict__ for item in result.strengths]),
        areas_for_improvement_json=json.dumps(
            [item.__dict__ for item in result.areas_for_improvement]
        ),
    )
    db.add(report)
    await db.commit()
    await db.refresh(report)
    return _report_to_out(report)
