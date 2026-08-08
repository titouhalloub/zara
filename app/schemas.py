"""Pydantic schemas -- the API's public contract, kept separate from ORM models
so internal DB shape can evolve without breaking clients."""
import datetime as dt

from pydantic import BaseModel, EmailStr, Field

from app.models import ScoringStatus


class JobCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    description: str = Field(..., min_length=1)
    must_have_skills: list[str] = Field(default_factory=list)


class JobOut(BaseModel):
    id: str
    title: str
    description: str
    must_have_skills: list[str]
    created_at: dt.datetime

    model_config = {"from_attributes": True}


class CandidateCreate(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=200)
    email: EmailStr
    resume_text: str = Field(..., min_length=1)


class CandidateOut(BaseModel):
    id: str
    full_name: str
    email: str
    created_at: dt.datetime

    model_config = {"from_attributes": True}


class ScoringResultOut(BaseModel):
    id: str
    job_id: str
    candidate_id: str
    status: ScoringStatus
    score: float | None
    rationale: str | None
    red_flags: list[str]
    error_message: str | None
    created_at: dt.datetime

    model_config = {"from_attributes": True}


class BatchScoreRequest(BaseModel):
    job_id: str
    candidate_ids: list[str] = Field(..., min_length=1, max_length=50)


class BatchScoreResponse(BaseModel):
    job_id: str
    submitted: int
    results: list[ScoringResultOut]


class InterviewTranscriptCreate(BaseModel):
    candidate_id: str
    job_id: str
    transcript_text: str = Field(..., min_length=1)


class InterviewTranscriptOut(BaseModel):
    id: str
    candidate_id: str
    job_id: str
    created_at: dt.datetime

    model_config = {"from_attributes": True}


class FeedbackItemOut(BaseModel):
    title: str
    detail: str


class FeedbackReportOut(BaseModel):
    id: str
    interview_id: str
    strengths: list[FeedbackItemOut]
    areas_for_improvement: list[FeedbackItemOut]
    created_at: dt.datetime


class CandidateQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class CandidateQueryResponse(BaseModel):
    resolved: bool
    answer: str | None
    matched_faq_id: str | None
    confidence: float
