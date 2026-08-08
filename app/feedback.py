"""
Structured post-interview feedback generation.

Two-pass design, mirroring the analyze-then-refine shape of Zara's
published approach: an initial pass reads the transcript and drafts
raw strengths/areas for improvement, then a second pass reflects on
that draft and rewrites it into consistently constructive, encouraging
language before it's shown to a candidate. Splitting these into two
calls (rather than one prompt asking for both at once) keeps the
"what did the candidate actually do" judgment separate from the "how
do we phrase this kindly" judgment, which is easier to evaluate and
tune independently.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.llm import LLMClient

DRAFT_SYSTEM_PROMPT = (
    "You are reviewing a candidate's interview transcript for an internal hiring "
    "assessment. List 2-3 concrete strengths and 2-3 concrete areas for improvement, "
    "based only on technical and role-relevant content -- ignore tone, communication "
    "style, and other soft skills. Be blunt and specific; this draft is for internal "
    "review only, not the candidate. Output plain text, short bullet-style lines."
)

REFINE_SYSTEM_PROMPT = (
    "You turn blunt internal review notes into feedback a candidate will actually "
    "read after an interview. Rewrite each point so it is specific, encouraging, and "
    "forward-looking -- phrase gaps as things the candidate can build on, never as "
    "flat criticism, and never imply they lack experience. Respond with ONLY a JSON "
    'object, no prose, no markdown fences, matching exactly: {"strengths": '
    '[{"title": "...", "detail": "..."}, ...], "areas_for_improvement": '
    '[{"title": "...", "detail": "..."}, ...]}. 2-3 items per list.'
)


@dataclass
class FeedbackItem:
    title: str
    detail: str


@dataclass
class FeedbackReport:
    strengths: list[FeedbackItem]
    areas_for_improvement: list[FeedbackItem]


def _fallback_report(transcript: str) -> FeedbackReport:
    """Deterministic offline fallback so the two-pass pipeline, parsing,
    and persistence layer are all still exercisable without an API key."""
    word_count = len(transcript.split())
    return FeedbackReport(
        strengths=[
            FeedbackItem(
                title="Engaged thoroughly with the questions",
                detail=f"[offline heuristic] The transcript ({word_count} words) shows "
                "sustained, detailed responses throughout the interview.",
            )
        ],
        areas_for_improvement=[
            FeedbackItem(
                title="Add more concrete detail",
                detail="[offline heuristic] Consider grounding answers with specific "
                "examples or metrics next time -- this is a generic placeholder since "
                "no LLM is configured.",
            )
        ],
    )


def _parse_report(raw_json: str) -> FeedbackReport:
    cleaned = re.sub(r"^```(json)?|```$", "", raw_json.strip(), flags=re.MULTILINE).strip()
    parsed = json.loads(cleaned)
    return FeedbackReport(
        strengths=[FeedbackItem(**item) for item in parsed["strengths"]],
        areas_for_improvement=[FeedbackItem(**item) for item in parsed["areas_for_improvement"]],
    )


async def generate_feedback(transcript: str, *, llm_client: LLMClient) -> FeedbackReport:
    draft = await llm_client.complete(
        system_prompt=DRAFT_SYSTEM_PROMPT,
        user_prompt=f"Interview transcript:\n{transcript}",
        max_tokens=400,
    )

    refined = await llm_client.complete(
        system_prompt=REFINE_SYSTEM_PROMPT,
        user_prompt=f"Internal review draft:\n{draft}\n\nOriginal transcript for context:\n{transcript}",
        max_tokens=500,
    )

    try:
        return _parse_report(refined)
    except (json.JSONDecodeError, KeyError, TypeError):
        # Covers both the offline heuristic client (which can't produce
        # real JSON) and any malformed real-model output -- either way
        # the caller still gets a valid, clearly-labeled report back.
        return _fallback_report(transcript)
