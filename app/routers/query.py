from fastapi import APIRouter, Request

from app.rag import resolve_query
from app.schemas import CandidateQueryRequest, CandidateQueryResponse

router = APIRouter(prefix="/candidate-queries", tags=["candidate-queries"])


@router.post("", response_model=CandidateQueryResponse)
async def ask_question(
    payload: CandidateQueryRequest, request: Request
) -> CandidateQueryResponse:
    resolution = await resolve_query(
        payload.question,
        faq_index=request.app.state.faq_index,
        llm_client=request.app.state.llm_client,
    )
    return CandidateQueryResponse(
        resolved=resolution.resolved,
        answer=resolution.answer,
        matched_faq_id=resolution.matched_faq_id,
        confidence=round(resolution.confidence, 3),
    )
