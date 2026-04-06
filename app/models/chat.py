from pydantic import BaseModel
from typing import Optional, Literal


class ChatRequest(BaseModel):
    kb_id: str
    question: str
    llm_provider: Optional[Literal["openai", "anthropic"]] = None  # overrides default
    llm_model: Optional[str] = None  # overrides default model for provider
    top_k: Optional[int] = None  # overrides default retrieval_top_k


class SourceChunk(BaseModel):
    text: str
    source: str
    chunk_index: int


class ChatResponse(BaseModel):
    kb_id: str
    question: str
    answer: str
    sources: list[SourceChunk]
    llm_provider: str
    llm_model: str
