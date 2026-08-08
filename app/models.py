"""
ORM models for the candidate-scoring domain.

Kept intentionally small: a Job, a Candidate, and a ScoringResult that
links the two. This is enough to demonstrate real relational modeling
(foreign keys, cascade behavior, indexed lookups) without padding the
schema with fields that don't serve the demo.
"""
import datetime as dt
import enum
import uuid

from sqlalchemy import DateTime, Enum, Float, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class ScoringStatus(str, enum.Enum):
    pending = "pending"
    scored = "scored"
    failed = "failed"


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    title: Mapped[str] = mapped_column(String(200), index=True)
    description: Mapped[str] = mapped_column(Text)
    must_have_skills: Mapped[str] = mapped_column(Text, default="")  # comma-separated
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    results: Mapped[list["ScoringResult"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )


class Candidate(Base):
    __tablename__ = "candidates"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    full_name: Mapped[str] = mapped_column(String(200))
    email: Mapped[str] = mapped_column(String(320), index=True, unique=True)
    resume_text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    results: Mapped[list["ScoringResult"]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan"
    )


class ScoringResult(Base):
    __tablename__ = "scoring_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id"), index=True)
    candidate_id: Mapped[str] = mapped_column(ForeignKey("candidates.id"), index=True)

    status: Mapped[ScoringStatus] = mapped_column(
        Enum(ScoringStatus), default=ScoringStatus.pending, index=True
    )
    score: Mapped[float | None] = mapped_column(Float, nullable=True)  # 0-100
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    red_flags: Mapped[str | None] = mapped_column(Text, nullable=True)  # comma-separated
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    job: Mapped["Job"] = relationship(back_populates="results")
    candidate: Mapped["Candidate"] = relationship(back_populates="results")


class InterviewTranscript(Base):
    __tablename__ = "interview_transcripts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    candidate_id: Mapped[str] = mapped_column(ForeignKey("candidates.id"), index=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id"), index=True)
    transcript_text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    feedback_report: Mapped["FeedbackReport | None"] = relationship(
        back_populates="interview", cascade="all, delete-orphan", uselist=False
    )


class FeedbackReport(Base):
    __tablename__ = "feedback_reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    interview_id: Mapped[str] = mapped_column(
        ForeignKey("interview_transcripts.id"), index=True, unique=True
    )
    strengths_json: Mapped[str] = mapped_column(Text)  # JSON-encoded list[{title, detail}]
    areas_for_improvement_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    interview: Mapped["InterviewTranscript"] = relationship(back_populates="feedback_report")
