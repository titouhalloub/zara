"""
LLM client abstraction for candidate/job fit scoring.

Design notes (why it's built this way):

- The rest of the app depends on the `LLMClient` protocol, not on
  Anthropic directly. That makes it trivial to swap providers or mock
  the client entirely in tests -- no network calls needed to test the
  scoring/business logic.
- `AnthropicLLMClient` calls the Messages API asynchronously via httpx,
  and asks for strict JSON output so downstream parsing is reliable
  instead of regex-scraping prose.
- `HeuristicLLMClient` is a deterministic, keyword-overlap based
  fallback. If no API key is configured the service still runs
  end-to-end -- useful for a reviewer running this demo without
  needing to hand out credentials.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.config import Settings

SCORING_SYSTEM_PROMPT = """You are a recruiting screening assistant. Given a job \
description and a candidate resume, evaluate fit.

Respond with ONLY a JSON object, no prose, no markdown fences, matching exactly:
{"score": <integer 0-100>, "rationale": "<one or two sentences>", "red_flags": ["<short phrase>", ...]}

Score reflects how well the candidate's demonstrated experience matches the job's \
requirements. red_flags should be empty if there are none -- do not invent issues."""


@dataclass
class ScoreResult:
    score: float
    rationale: str
    red_flags: list[str]


class LLMClient(Protocol):
    async def score_candidate(self, job_description: str, resume_text: str) -> ScoreResult: ...

    async def complete(self, system_prompt: str, user_prompt: str, max_tokens: int = 500) -> str:
        """General-purpose text completion, used by the feedback and RAG
        modules which need free-form or JSON output shaped differently
        than the fixed ScoreResult contract."""
        ...


class AnthropicLLMClient:
    """Calls Anthropic's Messages API directly over HTTPS (async)."""

    def __init__(self, settings: Settings):
        if not settings.anthropic_api_key:
            raise ValueError("anthropic_api_key is required for AnthropicLLMClient")
        self._api_key = settings.anthropic_api_key
        self._model = settings.anthropic_model
        self._timeout = settings.llm_timeout_seconds

    async def score_candidate(self, job_description: str, resume_text: str) -> ScoreResult:
        payload = {
            "model": self._model,
            "max_tokens": 400,
            "system": SCORING_SYSTEM_PROMPT,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"JOB DESCRIPTION:\n{job_description}\n\n"
                        f"CANDIDATE RESUME:\n{resume_text}"
                    ),
                }
            ],
        }
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        text_blocks = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
        raw_text = "\n".join(text_blocks).strip()
        raw_text = re.sub(r"^```(json)?|```$", "", raw_text, flags=re.MULTILINE).strip()

        parsed = json.loads(raw_text)
        return ScoreResult(
            score=float(parsed["score"]),
            rationale=str(parsed["rationale"]),
            red_flags=[str(f) for f in parsed.get("red_flags", [])],
        )

    async def complete(self, system_prompt: str, user_prompt: str, max_tokens: int = 500) -> str:
        payload = {
            "model": self._model,
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        text_blocks = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
        raw_text = "\n".join(text_blocks).strip()
        return re.sub(r"^```(json)?|```$", "", raw_text, flags=re.MULTILINE).strip()


class HeuristicLLMClient:
    """Deterministic offline fallback: keyword-overlap scoring.

    Not a substitute for real LLM judgment -- it exists purely so the
    API contract, concurrency pattern, and persistence layer can be
    exercised end-to-end without an API key.
    """

    _WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.#-]{2,}")

    async def score_candidate(self, job_description: str, resume_text: str) -> ScoreResult:
        job_terms = set(w.lower() for w in self._WORD_RE.findall(job_description))
        resume_terms = set(w.lower() for w in self._WORD_RE.findall(resume_text))

        if not job_terms:
            overlap_ratio = 0.0
        else:
            overlap_ratio = len(job_terms & resume_terms) / len(job_terms)

        score = round(min(overlap_ratio * 140, 100), 1)  # scaled, capped at 100
        matched = sorted(job_terms & resume_terms)[:6]
        rationale = (
            f"[offline heuristic] Resume overlaps with {len(job_terms & resume_terms)} of "
            f"{len(job_terms)} key job terms (e.g. {', '.join(matched) or 'none'})."
        )
        red_flags = [] if overlap_ratio > 0.15 else ["low keyword overlap with job description"]
        return ScoreResult(score=score, rationale=rationale, red_flags=red_flags)

    async def complete(self, system_prompt: str, user_prompt: str, max_tokens: int = 500) -> str:
        # Deterministic stand-in so callers (feedback generation, RAG
        # answer synthesis) can be exercised offline. Callers that need
        # structured JSON pass a `[[JSON_ECHO]]` marker they can detect;
        # here we just echo a clearly-labeled placeholder.
        snippet = user_prompt.strip().splitlines()[0][:120] if user_prompt.strip() else ""
        return (
            "[offline heuristic completion -- no ANTHROPIC_API_KEY configured] "
            f"Received prompt starting with: {snippet!r}"
        )


def build_llm_client(settings: Settings) -> LLMClient:
    if settings.anthropic_api_key:
        return AnthropicLLMClient(settings)
    return HeuristicLLMClient()
