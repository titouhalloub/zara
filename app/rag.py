"""
Candidate query resolution via retrieval-augmented generation.

Mirrors the shape of Zara's published design: incoming questions are
embedded and compared against a precompiled FAQ set purely on their
*question* text (not the answers -- this keeps the match signal tied
to what the candidate is actually asking, not incidental overlap with
answer content). Only high-confidence matches are allowed to trigger
an automated response; anything below the threshold is deliberately
left unanswered here so it can be routed to a human instead of
guessing.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.embeddings import TfidfIndex, cosine_similarity
from app.llm import LLMClient

FAQ_SEED: list[dict[str, str]] = [
    {
        "id": "faq-timeline",
        "question": "How long does the hiring process take?",
        "answer": "Most candidates hear back within 5-7 business days of completing "
        "their interview.",
    },
    {
        "id": "faq-retry",
        "question": "Can I retake the interview if I made a mistake?",
        "answer": "Interviews can't be retaken once submitted, but you can request "
        "detailed feedback afterward to help you prepare for future opportunities.",
    },
    {
        "id": "faq-format",
        "question": "What format is the interview in, live or recorded?",
        "answer": "The interview is a live, conversational AI-led session -- questions "
        "adapt in real time based on how you respond.",
    },
    {
        "id": "faq-feedback",
        "question": "Will I get feedback if I'm not selected?",
        "answer": "Yes -- if you're not moved forward, you can request a structured "
        "feedback report covering specific strengths and areas to improve.",
    },
    {
        "id": "faq-tech-issues",
        "question": "What should I do if I have technical problems during the interview?",
        "answer": "Refresh the page and rejoin using the same link -- your progress up "
        "to that point is saved automatically.",
    },
]

ANSWER_SYSTEM_PROMPT = (
    "You are a candidate support assistant for a hiring platform. You have been "
    "given a candidate's question and a matched FAQ entry that answers a similar "
    "question. Rephrase the FAQ answer into a warm, concise, direct reply to the "
    "candidate's specific wording. Do not introduce any information beyond what's "
    "in the FAQ answer. Reply with the answer text only, no preamble."
)


@dataclass
class QueryResolution:
    resolved: bool
    answer: str | None
    matched_faq_id: str | None
    confidence: float


class FaqIndex:
    """Holds the FAQ set and its TF-IDF vectors, built once at startup."""

    def __init__(self, faqs: list[dict[str, str]]):
        self.faqs = faqs
        self._tfidf = TfidfIndex([f["question"] for f in faqs])
        self._vectors = self._tfidf.embed_corpus()

    def best_match(self, query: str) -> tuple[dict[str, str], float] | None:
        if not self.faqs:
            return None
        query_vec = self._tfidf.embed(query)
        scored = [
            (faq, cosine_similarity(query_vec, vec))
            for faq, vec in zip(self.faqs, self._vectors, strict=True)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[0]


async def resolve_query(
    question: str,
    *,
    faq_index: FaqIndex,
    llm_client: LLMClient,
    similarity_threshold: float = 0.35,
) -> QueryResolution:
    match = faq_index.best_match(question)
    if match is None:
        return QueryResolution(resolved=False, answer=None, matched_faq_id=None, confidence=0.0)

    faq, confidence = match
    if confidence < similarity_threshold:
        # Deliberately don't answer -- low-confidence auto-replies are
        # worse than escalating to a human, which is the whole point
        # of gating on similarity rather than always answering.
        return QueryResolution(
            resolved=False, answer=None, matched_faq_id=None, confidence=confidence
        )

    answer = await llm_client.complete(
        system_prompt=ANSWER_SYSTEM_PROMPT,
        user_prompt=f"Candidate question: {question}\n\nMatched FAQ answer: {faq['answer']}",
        max_tokens=200,
    )

    # The offline heuristic client can't meaningfully rephrase text, so
    # fall back to the matched answer verbatim rather than surfacing
    # its placeholder string to a candidate.
    if answer.startswith("[offline heuristic completion"):
        answer = faq["answer"]

    return QueryResolution(
        resolved=True, answer=answer, matched_faq_id=faq["id"], confidence=confidence
    )
