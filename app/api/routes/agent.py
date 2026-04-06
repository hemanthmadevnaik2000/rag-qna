from fastapi import APIRouter, HTTPException

from app.models.chat import ChatRequest, ChatResponse, SourceChunk
from app.services.rag_agent import answer_question
from app.core.logging import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/agent", tags=["Agent"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Ask a question against a knowledge base.

    - **kb_id**: The knowledge base to query.
    - **question**: The question to answer.
    - **llm_provider**: Optional override — `openai` or `anthropic`.
    - **llm_model**: Optional model name override for the chosen provider.
    - **top_k**: How many chunks to retrieve (defaults to config value).
    """
    log.info("Chat request kb_id=%s question=%r", request.kb_id, request.question[:120])
    try:
        result = answer_question(
            kb_id=request.kb_id,
            question=request.question,
            llm_provider=request.llm_provider,
            llm_model=request.llm_model,
            top_k=request.top_k,
        )
    except ValueError as e:
        log.warning("Bad chat request kb_id=%s: %s", request.kb_id, e)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        log.error("Agent error kb_id=%s: %s", request.kb_id, e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Agent error: {e}")

    return ChatResponse(
        kb_id=request.kb_id,
        question=request.question,
        answer=result["answer"],
        sources=[SourceChunk(**s) for s in result["sources"]],
        llm_provider=result["llm_provider"],
        llm_model=result["llm_model"],
    )
